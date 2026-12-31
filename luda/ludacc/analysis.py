"""Conservative call-graph, address-space and collective-participation analysis.

Helpers are emitted once per kernel graph, with a single inferred space per
pointer parameter. Unknown provenance or conflicting call sites fail closed.
"""
import ast
import operator
from pathlib import Path

from clang import cindex as cx
from .compiler import (BUILTINS, CALLS, BARRIER, children, fail, has_attr,
                       value_type, validate_body)

SHUFFLES = {'__shfl_sync', '__shfl_xor_sync', '__shfl_down_sync', '__shfl_up_sync'}
WARP = SHUFFLES | {'__ballot_sync', '__any_sync', '__all_sync', '__syncwarp'}
COLLECTIVES = WARP | {'__syncthreads'}

# Every lane executes the shuffle, even when its CUDA boundary result is itself.
# XOR may read earlier subgroups, but must not read a later subgroup.
WARP_PRELUDE = '''template<typename T>
inline T __ludacc_shfl_sync(uint mask, T value, int src, int width, uint lane) {
    uint target = (lane & ~uint(width - 1)) + (uint(src) & uint(width - 1));
    return simd_shuffle(value, target);
}
template<typename T>
inline T __ludacc_shfl_xor_sync(uint mask, T value, int delta, int width, uint lane) {
    uint target = lane ^ uint(delta);
    bool valid = target < ((lane & ~uint(width - 1)) + uint(width));
    T shuffled = simd_shuffle(value, valid ? target : lane);
    return valid ? shuffled : value;
}
template<typename T>
inline T __ludacc_shfl_down_sync(uint mask, T value, uint delta, int width, uint lane) {
    bool valid = delta < uint(width) - (lane & uint(width - 1));
    T shuffled = simd_shuffle(value, valid ? lane + delta : lane);
    return valid ? shuffled : value;
}
template<typename T>
inline T __ludacc_shfl_up_sync(uint mask, T value, uint delta, int width, uint lane) {
    bool valid = delta <= (lane & uint(width - 1));
    T shuffled = simd_shuffle(value, valid ? lane - delta : lane);
    return valid ? shuffled : value;
}
inline uint __ludacc_ballot_sync(uint mask, int p) { return uint(static_cast<simd_vote::vote_t>(simd_ballot(bool(p)))); }
inline int __ludacc_any_sync(uint mask, int p) { return int(simd_any(bool(p))); }
inline int __ludacc_all_sync(uint mask, int p) { return int(simd_all(bool(p))); }
inline void __ludacc_syncwarp(uint mask = 0xffffffffu) {
    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}

'''


def body_of(fn):
    body = next((n for n in fn.get_children() if n.kind.name == 'COMPOUND_STMT'), None)
    if body is None:
        fail(fn, 'kernel and helper declarations require a definition')
    return body


def builtin(ref):
    return bool(ref.location.file and Path(ref.location.file.name).name == 'compat.h')


def key(node):
    return node.get_usr()


def constant(node):
    """Evaluate a deliberately small integral constant subset, never Python eval."""
    parts = []
    for t in node.get_tokens():
        word = t.spelling
        if t.kind == cx.TokenKind.COMMENT:
            continue
        if t.kind == cx.TokenKind.LITERAL:
            word = word.rstrip('uUlL')
        elif word == 'warpSize':
            word = '32'
        elif t.kind == cx.TokenKind.IDENTIFIER:
            ref = next((n.referenced for n in node.walk_preorder()
                        if n.kind.name == 'DECL_REF_EXPR' and n.spelling == word), None)
            if ref and ref.type.is_const_qualified() and children(ref):
                word = str(constant(children(ref)[-1]))
            else:
                raise ValueError('not constant')
        parts.append(word)
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.BitOr: operator.or_, ast.BitAnd: operator.and_, ast.BitXor: operator.xor,
           ast.LShift: operator.lshift, ast.RShift: operator.rshift}
    def calc(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](calc(n.left), calc(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.Invert, ast.USub, ast.UAdd)):
            return {ast.Invert: operator.invert, ast.USub: operator.neg, ast.UAdd: operator.pos}[type(n.op)](calc(n.operand))
        raise ValueError('not constant')
    return calc(ast.parse(' '.join(parts), mode='eval').body)


class Context:
    def __init__(self, kernel, functions, source):
        self.kernel, self.source = kernel, source
        definitions = {key(f): f for f in functions}
        self.functions = {}
        def visit(fn):
            if key(fn) in self.functions:
                return
            self.functions[key(fn)] = fn
            for n in body_of(fn).walk_preorder():
                if n.kind.name == 'CALL_EXPR' and n.referenced and key(n.referenced) in definitions:
                    callee = definitions[key(n.referenced)]
                    if not has_attr(callee, 'CUDADEVICE_ATTR'):
                        fail(n, 'calls must target __device__ helpers')
                    visit(callee)
        visit(kernel)
        self.shared, self.dynamic, self.spaces, self.used = [], [], {}, set()
        self.warp = False
        self.helpers = {k: f'__ludacc_{kernel.spelling}_helper_{i}'
                        for i, k in enumerate(self.functions) if k != key(kernel)}
        for fn in self.functions.values():
            validate_body(body_of(fn), list(fn.get_arguments()), self.functions)
            if fn != kernel:
                if fn.result_type.kind != cx.TypeKind.VOID:
                    value_type(fn.result_type, fn)
                for p in fn.get_arguments():
                    if any(t.spelling == '=' for t in p.get_tokens()):
                        fail(p, 'default helper arguments are unsupported')
            for n in body_of(fn).walk_preorder():
                if n.kind.name == 'VAR_DECL' and has_attr(n, 'CUDASHARED_ATTR'):
                    dynamic = n.type.kind == cx.TypeKind.INCOMPLETEARRAY
                    top_level = any(n in children(stmt) for stmt in children(body_of(fn)) if stmt.kind.name == 'DECL_STMT')
                    if dynamic or fn != kernel or not top_level:
                        name = f'__ludacc_shared_{len(self.shared)}'
                        self.shared.append((n, name, dynamic))
                        if dynamic:
                            self.dynamic.append(n)
                if n.kind.name == 'DECL_REF_EXPR' and n.spelling in BUILTINS and n.referenced and builtin(n.referenced):
                    self.used.add(n.spelling)
                if n.kind.name == 'CALL_EXPR' and n.spelling in WARP:
                    self.warp = True
                    self.check_warp(n)
        if len(self.dynamic) > 1:
            fail(self.dynamic[1], 'only one extern __shared__ declaration per kernel call graph is supported')
        if self.warp:
            self.used.add('threadIdx')
        for p in kernel.get_arguments():
            if p.type.kind == cx.TypeKind.POINTER:
                self.spaces[key(p)] = 'device'
        # Propagate known pointer provenance through arbitrarily deep helper calls.
        for _ in range(len(self.functions) + 1):
            for fn in self.functions.values():
                for n in body_of(fn).walk_preorder():
                    if n.kind.name != 'CALL_EXPR' or not n.referenced or key(n.referenced) not in self.helpers:
                        continue
                    callee = self.functions[key(n.referenced)]
                    for p, arg in zip(callee.get_arguments(), n.get_arguments()):
                        if p.type.kind != cx.TypeKind.POINTER:
                            continue
                        space = self.provenance(arg)
                        if space:
                            if key(p) in self.spaces and self.spaces[key(p)] != space:
                                fail(n, 'ambiguous helper pointer address space (device vs threadgroup)')
                            self.spaces[key(p)] = space
        for fn in self.functions.values():
            for p in fn.get_arguments():
                if p.type.kind == cx.TypeKind.POINTER:
                    value_type(p.type.get_pointee(), p)
                    if key(p) not in self.spaces:
                        fail(p, 'ambiguous helper pointer address space')
            for n in body_of(fn).walk_preorder():
                if n.kind.name == 'CALL_EXPR' and n.referenced and key(n.referenced) in self.helpers:
                    for p, arg in zip(self.functions[key(n.referenced)].get_arguments(), n.get_arguments()):
                        if p.type.kind == cx.TypeKind.POINTER and not self.provenance(arg):
                            fail(arg, 'ambiguous helper pointer address space')
        self.check_uniformity()

    def provenance(self, expr):
        spaces = set()
        for n in expr.walk_preorder():
            if n.kind.name != 'DECL_REF_EXPR' or not n.referenced:
                continue
            ref = n.referenced
            if has_attr(ref, 'CUDASHARED_ATTR'):
                spaces.add('threadgroup')
            elif ref.type.kind in (cx.TypeKind.POINTER, cx.TypeKind.CONSTANTARRAY):
                spaces.add(self.spaces.get(key(ref), 'unknown'))
        if len(spaces) > 1:
            fail(expr, 'ambiguous helper pointer address space')
        return next(iter(spaces)) if spaces and 'unknown' not in spaces else None

    def check_warp(self, node):
        args = list(node.get_arguments())
        # Default arguments have no source extent in the caller.
        args = [a for a in args if a.extent.start.offset >= node.extent.start.offset
                and a.extent.end.offset <= node.extent.end.offset and list(a.get_tokens())]
        if args:
            try:
                mask = constant(args[0])
            except (ValueError, SyntaxError, TypeError):
                mask = None
            if mask not in (0xffffffff, -1):
                fail(node, 'warp operations require a compile-time full mask 0xffffffff; partial masks are unsupported')
        if node.spelling in SHUFFLES:
            payload = args[1]
            while payload.kind.name == 'UNEXPOSED_EXPR' and children(payload):
                payload = children(payload)[0]
            if value_type(payload.type, payload).name not in ('int', 'uint', 'float'):
                fail(args[1], 'shuffle payload must be a 32-bit scalar')
            try:
                width = constant(args[3]) if len(args) == 4 else 32
            except (ValueError, SyntaxError, TypeError):
                width = None
            if width not in (1, 2, 4, 8, 16, 32):
                fail(node, 'shuffle width must be a compile-time power of two in 1..32')

    def check_uniformity(self):
        tainted = set()
        def divergent(n):
            for x in n.walk_preorder():
                if x.kind.name == 'DECL_REF_EXPR' and ((x.spelling == 'threadIdx' and x.referenced and builtin(x.referenced)) or (x.referenced and key(x.referenced) in tainted)):
                    return True
                # Memory values and helper return values are conservatively varying.
                if x.kind.name == 'ARRAY_SUBSCRIPT_EXPR' or (x.kind.name == 'UNARY_OPERATOR' and next(iter(x.get_tokens())).spelling == '*'):
                    return True
                if x.kind.name == 'CALL_EXPR' and x.referenced and key(x.referenced) in self.helpers:
                    return True
                if x.kind.name == 'CALL_EXPR' and x.spelling in SHUFFLES:
                    return True
            return False
        def controls(n):
            cs = children(n)
            if n.kind.name in ('IF_STMT', 'WHILE_STMT', 'CONDITIONAL_OPERATOR'):
                return cs[:1]
            if n.kind.name == 'DO_STMT':
                return cs[-1:]
            if n.kind.name == 'FOR_STMT':
                return cs[:-1]
            if n.kind.name == 'BINARY_OPERATOR' and any(t.spelling in ('&&', '||') for t in n.get_tokens()):
                return cs[:1]
            return []
        def propagate(n, varying=False):
            cs = children(n)
            control_varying = any(divergent(c) for c in controls(n))
            if n.kind.name == 'VAR_DECL' and (varying or divergent(n)):
                tainted.add(key(n))
            if n.kind.name in ('BINARY_OPERATOR', 'COMPOUND_ASSIGNMENT_OPERATOR', 'UNARY_OPERATOR'):
                words = [t.spelling for t in n.get_tokens()]
                if any(w in ('=', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<=', '>>=', '++', '--') for w in words):
                    if cs and (varying or divergent(n)):
                        lhs = cs[0]
                        while lhs.kind.name in ('UNEXPOSED_EXPR', 'PAREN_EXPR') and children(lhs):
                            lhs = children(lhs)[0]
                        if lhs.kind.name == 'DECL_REF_EXPR' and lhs.referenced:
                            tainted.add(key(lhs.referenced))
            if n.kind.name == 'CALL_EXPR' and n.referenced and key(n.referenced) in self.helpers:
                for p, arg in zip(self.functions[key(n.referenced)].get_arguments(), n.get_arguments()):
                    if divergent(arg):
                        tainted.add(key(p))
            for c in cs:
                propagate(c, varying or control_varying)
        while True:
            old = set(tainted)
            for f in self.functions.values():
                propagate(body_of(f))
            if old == tainted:
                break
        collective_fns = set()
        while True:
            old = set(collective_fns)
            for k, f in self.functions.items():
                if any(n.kind.name == 'CALL_EXPR' and (n.spelling in COLLECTIVES or
                       (n.referenced and key(n.referenced) in collective_fns)) for n in body_of(f).walk_preorder()):
                    collective_fns.add(k)
            if old == collective_fns:
                break
        def collective(n):
            return n.kind.name == 'CALL_EXPR' and (n.spelling in COLLECTIVES or
                   (n.referenced and key(n.referenced) in collective_fns))
        def check(n, varying=False):
            cs = children(n)
            if collective(n) and varying:
                fail(n, 'divergent collective/barrier participation is unsupported (threadIdx-dependent control flow)')
            cv = any(divergent(c) for c in controls(n))
            for c in cs:
                check(c, varying or cv)
        for k, fn in self.functions.items():
            body = body_of(fn)
            check(body)
            if k in collective_fns:
                sites = [n.extent.start.offset for n in body.walk_preorder() if collective(n)]
                for loop in body.walk_preorder():
                    if loop.kind.name in ('FOR_STMT', 'WHILE_STMT', 'DO_STMT') and any(collective(n) for n in loop.walk_preorder()):
                        for n in loop.walk_preorder():
                            if n.kind.name == 'RETURN_STMT':
                                fail(n, 'early exits in collective loops are unsupported')
                for n in body.walk_preorder():
                    if n.kind.name in ('BREAK_STMT', 'CONTINUE_STMT') or (n.kind.name == 'RETURN_STMT' and n.extent.end.offset <= max(sites)):
                        fail(n, 'early exits before collectives are unsupported')

    def shared_bindings(self, helper=False):
        result = []
        for n, name, dynamic in self.shared:
            if helper or dynamic:
                typ = n.type.element_type
                val = value_type(typ, n)
                result.append(f'threadgroup {val.name}* {name}' + (' [[threadgroup(0)]]' if not helper else ''))
        return result

    def hoisted_declarations(self):
        return [f'    threadgroup {value_type(n.type.element_type, n).name} {name}[{n.type.element_count}];'
                for n, name, dynamic in self.shared if not dynamic]

    def extras(self):
        return [BUILTINS[n][0] for n in BUILTINS if n in self.used] + [name for _, name, _ in self.shared]

    def body_edits(self, fn, body, tokens):
        edits = {}
        removed = []
        shared_names = {key(n): name for n, name, _ in self.shared}
        def edit(n, text):
            edits[(n.extent.start.offset, n.extent.end.offset)] = text
        for n in body.walk_preorder():
            if n.kind.name == 'VAR_DECL' and key(n) in shared_names:
                # A shared declaration occupies its own declaration statement.
                parent = next(p for p in body.walk_preorder() if p.kind.name == 'DECL_STMT' and n in children(p))
                if len(children(parent)) != 1:
                    fail(n, 'hoisted shared declarations must use separate statements')
                edit(parent, '')
                removed.append((parent.extent.start.offset, parent.extent.end.offset))
            if n.kind.name == 'DECL_REF_EXPR' and n.referenced:
                ref = n.referenced
                if key(ref) in shared_names:
                    edit(n, shared_names[key(ref)])
                elif ref.spelling in BUILTINS and builtin(ref):
                    edit(n, BUILTINS[ref.spelling][0])
                elif ref.spelling == 'warpSize' and builtin(ref):
                    edit(n, '32')
                elif ref.kind.name == 'FUNCTION_DECL':
                    if key(ref) in self.helpers:
                        edit(n, self.helpers[key(ref)])
                    elif ref.spelling in CALLS:
                        edit(n, CALLS[ref.spelling])
                    elif ref.spelling in WARP:
                        edit(n, '__ludacc_' + ref.spelling[2:])
            if n.kind.name == 'CALL_EXPR':
                if n.spelling == '__syncthreads':
                    edit(n, BARRIER)
                elif n.referenced and key(n.referenced) in self.helpers:
                    extra = self.extras()
                    if extra:
                        pos = n.extent.end.offset - 1
                        edits[(pos, pos)] = (', ' if list(n.get_arguments()) else '') + ', '.join(extra)
                elif n.spelling in SHUFFLES:
                    args = [a for a in n.get_arguments() if a.extent.start.offset >= n.extent.start.offset and a.extent.end.offset <= n.extent.end.offset and list(a.get_tokens())]
                    pos = n.extent.end.offset - 1
                    edits[(pos, pos)] = (', 32' if len(args) == 3 else '') + ', (__ludacc_tid.x & 31u)'
        for t in tokens:
            a, b = t.extent.start.offset, t.extent.end.offset
            if body.extent.start.offset <= a < body.extent.end.offset and not any(x <= a < y for x,y in removed):
                if t.spelling == '__shared__':
                    edits[(a,b)] = 'threadgroup'
                elif t.spelling == '_Float16' or (t.spelling == '__half' and t.cursor.kind.name == 'TYPE_REF'):
                    edits[(a,b)] = 'half'
        # Drop edits inside removed declarations (e.g. array extent references).
        edits = {(a,b): v for (a,b),v in edits.items() if not any(x <= a and b <= y and (a,b) != (x,y) for x,y in removed)}
        return edits, self.used

    def emit_helpers(self, tokens):
        output = []
        # Forward declarations avoid dependence on input/helper graph order.
        signatures = {}
        for k, name in self.helpers.items():
            fn = self.functions[k]
            params = []
            for p in fn.get_arguments():
                if p.type.kind == cx.TypeKind.POINTER:
                    typ = p.type.get_pointee()
                    params.append(f'{self.spaces[key(p)]} {"const " if typ.is_const_qualified() else ""}{value_type(typ,p).name}* {p.spelling}')
                else:
                    params.append(f'{value_type(p.type,p).name} {p.spelling}')
            params += [f'uint3 {BUILTINS[n][0]}' for n in BUILTINS if n in self.used]
            params += self.shared_bindings(helper=True)
            ret = 'void' if fn.result_type.kind == cx.TypeKind.VOID else value_type(fn.result_type, fn).name
            signatures[k] = f'inline {ret} {name}(' + ', '.join(params) + ')'
            output.append(signatures[k] + ';\n')
        for k in self.helpers:
            fn = self.functions[k]
            body = body_of(fn)
            start,end = body.extent.start.offset, body.extent.end.offset
            result = self.source[start:end]
            edits,_ = self.body_edits(fn, body, tokens)
            for (a,b), text in sorted(edits.items(), reverse=True):
                result = result[:a-start] + text.encode() + result[b-start:]
            output.append(signatures[k] + ' ' + result.decode() + '\n\n')
        return ''.join(output)
