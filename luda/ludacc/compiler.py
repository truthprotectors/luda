"""Clang declarations/types and source-range edits, never regex CUDA parsing.

The body emitter preserves source text with AST-selected edits. Validation closes
this intentionally small subset before any output is returned. Shared-memory, helper and collective analysis lives in analysis.py.
"""
from dataclasses import dataclass
import json
from pathlib import Path

from clang import cindex as cx

# libclang 18 exposes CXType_Float16=32 but omits it from its Python enum.
if not hasattr(cx.TypeKind, "FLOAT16"):
    cx.TypeKind.FLOAT16 = cx.TypeKind(32)


class CompileError(Exception):
    """A source-located diagnostic suitable for the CLI."""


def fail(node, message):
    loc = node.location
    raise CompileError(f"{loc.file}:{loc.line}:{loc.column}: error: {message}")


BUILTINS = {
    "threadIdx": ("__ludacc_tid", "thread_position_in_threadgroup"),
    "blockIdx": ("__ludacc_bid", "threadgroup_position_in_grid"),
    "blockDim": ("__ludacc_bdim", "threads_per_threadgroup"),
    "gridDim": ("__ludacc_gdim", "threadgroups_per_grid"),
}
MATH = {name + "f": "metal::" + name for name in ("sqrt", "exp", "log", "fma", "fmin", "fmax")}
CALLS = {**MATH, "make_float4": "float4"}
BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)"
# Explicit portable Metal layouts; do not inherit host long/bool/vector ABI.
TYPES = {
    "bool": ("bool", 1, 1), "char": ("char", 1, 1),
    "signed char": ("char", 1, 1), "unsigned char": ("uchar", 1, 1),
    "short": ("short", 2, 2), "unsigned short": ("ushort", 2, 2),
    "int": ("int", 4, 4), "unsigned int": ("uint", 4, 4),
    "float": ("float", 4, 4), "_Float16": ("half", 2, 2),
    "float __attribute__((ext_vector_type(4)))": ("float4", 16, 16),
}


@dataclass(frozen=True)
class ValueType:
    name: str
    size: int
    alignment: int


def value_type(typ, node):
    canon = typ.get_canonical()
    spelling = canon.spelling
    if canon.is_volatile_qualified():
        fail(node, "volatile types are unsupported")
    if spelling.startswith("const "):
        spelling = spelling[6:]
    if spelling not in TYPES:
        fail(node, f"unsupported type '{typ.spelling}'")
    return ValueType(*TYPES[spelling])


def align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def children(node):
    return list(node.get_children())


def has_attr(node, name):
    return any(c.kind.name == name for c in node.get_children())


def check_tokens(tokens):
    """Lexical diagnostics also cover features for which CUDA headers are absent.

    Comments and ordinary string literals are never interpreted as code. PTX
    strings are diagnosed through their enclosing asm keyword.
    """
    rejected = {
        "asm": "inline PTX/asm is unsupported", "__asm": "inline PTX/asm is unsupported",
        "__asm__": "inline PTX/asm is unsupported",
        "__constant__": "__constant__ symbols are unsupported",
        "printf": "device printf is unsupported",
        "double": "double/FP64 is unsupported",
        "wmma": "wmma/mma is unsupported", "mma": "wmma/mma is unsupported",
        "cooperative_groups": "cooperative groups are unsupported",
        "texture": "textures are unsupported", "surface": "textures/surfaces are unsupported",
        "cudaTextureObject_t": "textures are unsupported",
        "cudaSurfaceObject_t": "textures/surfaces are unsupported",
    }
    code = [t for t in tokens if t.kind != cx.TokenKind.COMMENT]
    for i, token in enumerate(code):
        word = token.spelling
        if token.kind == cx.TokenKind.LITERAL:
            continue
        if word in ("asm", "__asm", "__asm__"):
            for following in code[i+1:]:
                if following.spelling == ";":
                    break
                if following.kind == cx.TokenKind.LITERAL and "cp.async" in following.spelling:
                    fail(token, "cp.async is unsupported (inline PTX/asm)")
                if following.kind == cx.TokenKind.LITERAL and "mma.sync" in following.spelling:
                    fail(token, "wmma/mma is unsupported (inline PTX/asm)")
        if word in rejected:
            fail(token, rejected[word])
        if word == "<<<":
            fail(token, "device-side kernel launches are unsupported")
        if word == "cp" and [t.spelling for t in code[i+1:i+3]] == [".", "async"]:
            fail(token, "cp.async is unsupported")
        if word.startswith(("__pipeline_", "__cp_async")):
            fail(token, "cp.async is unsupported")
        if word.startswith(("tex1D", "tex2D", "tex3D")):
            fail(token, "textures are unsupported")
        if word.startswith("__ludacc_"):
            fail(token, "the __ludacc_ prefix is reserved")
        if word == "#" and i + 1 < len(code):
            if code[i+1].spelling != "include":
                fail(token, "user preprocessor directives are unsupported")
            header = []
            for part in code[i+2:]:
                if part.location.line != token.location.line:
                    break
                header.append(part.spelling)
            if "".join(header) not in ('<cuda_runtime.h>', '"cuda_runtime.h"',
                                        '<cuda_fp16.h>', '"cuda_fp16.h"'):
                fail(token, "only bundled cuda_runtime.h and cuda_fp16.h includes are supported")


def check_recursion(functions):
    definitions = {f.get_usr(): f for f in functions if f.is_definition()}
    visiting, done = set(), set()

    def visit(key):
        if key in done:
            return
        visiting.add(key)
        for node in definitions[key].walk_preorder():
            if node.kind == cx.CursorKind.CALL_EXPR and node.referenced:
                target = node.referenced.get_usr()
                if target in visiting:
                    fail(node, "recursion is unsupported")
                if target in definitions:
                    visit(target)
        visiting.remove(key)
        done.add(key)

    for key in definitions:
        visit(key)


# Expressions/statements whose C++ spelling has the same meaning in this subset.
ALLOWED = set("""COMPOUND_STMT DECL_STMT VAR_DECL INTEGER_LITERAL FLOATING_LITERAL
CXX_BOOL_LITERAL_EXPR UNEXPOSED_EXPR BINARY_OPERATOR UNARY_OPERATOR
COMPOUND_ASSIGNMENT_OPERATOR PAREN_EXPR ARRAY_SUBSCRIPT_EXPR MEMBER_REF_EXPR
DECL_REF_EXPR CALL_EXPR IF_STMT FOR_STMT WHILE_STMT DO_STMT BREAK_STMT
CONTINUE_STMT RETURN_STMT NULL_STMT CONDITIONAL_OPERATOR CSTYLE_CAST_EXPR
CXX_STATIC_CAST_EXPR CXX_FUNCTIONAL_CAST_EXPR INIT_LIST_EXPR TYPE_REF CUDASHARED_ATTR""".split())


def validate_body(body, params, helpers=()):
    from .analysis import WARP
    param_ids = {p.get_usr() for p in params}
    for node in body.walk_preorder():
        if node.kind.name not in ALLOWED:
            fail(node, f"unsupported construct {node.kind.name}")
        typ = node.type.get_canonical()
        if typ.kind in (cx.TypeKind.DOUBLE, cx.TypeKind.LONGDOUBLE):
            fail(node, "double/FP64 is unsupported (including unsuffixed floating literals)")
        if node.kind == cx.CursorKind.VAR_DECL:
            if node.storage_class == cx.StorageClass.STATIC and not has_attr(node, "CUDASHARED_ATTR"):
                fail(node, "static local storage is unsupported")
            if typ.kind in (cx.TypeKind.CONSTANTARRAY, cx.TypeKind.INCOMPLETEARRAY):
                value_type(typ.element_type, node)
                if typ.kind == cx.TypeKind.CONSTANTARRAY and typ.element_count <= 0:
                    fail(node, "arrays must have a positive static extent")
            else:
                value_type(typ, node)
            if typ.kind == cx.TypeKind.INCOMPLETEARRAY and not has_attr(node, "CUDASHARED_ATTR"):
                fail(node, "only extern __shared__ may have incomplete array type")
            if has_attr(node, "CUDASHARED_ATTR"):
                if typ.kind not in (cx.TypeKind.CONSTANTARRAY, cx.TypeKind.INCOMPLETEARRAY):
                    fail(node, "__shared__ requires an array")
                if typ.kind == cx.TypeKind.INCOMPLETEARRAY and node.storage_class != cx.StorageClass.EXTERN:
                    fail(node, "dynamic __shared__ requires extern")
                if any(t.spelling in ("=", "{") for t in node.get_tokens()):
                    fail(node, "__shared__ array initializers are unsupported")
        if node.kind == cx.CursorKind.CALL_EXPR:
            ref = node.referenced
            if not ref or ref.kind != cx.CursorKind.FUNCTION_DECL:
                fail(node, "indirect calls are unsupported")
            if ref.spelling not in CALLS and ref.spelling not in WARP and ref.spelling != "__syncthreads" and ref.get_usr() not in helpers:
                fail(node, f"unsupported call '{ref.spelling}'")
        if node.kind in (cx.CursorKind.CSTYLE_CAST_EXPR, cx.CursorKind.CXX_STATIC_CAST_EXPR, cx.CursorKind.CXX_FUNCTIONAL_CAST_EXPR):
            value_type(typ, node)
        if node.kind == cx.CursorKind.DECL_REF_EXPR and node.referenced:
            ref = node.referenced
            if ref.kind == cx.CursorKind.VAR_DECL and ref.semantic_parent.kind == cx.CursorKind.TRANSLATION_UNIT:
                if ref.spelling not in BUILTINS and ref.spelling != "warpSize" and not has_attr(ref, "CUDASHARED_ATTR"):
                    fail(node, "global device symbols are unsupported")
            if ref.kind == cx.CursorKind.PARM_DECL and ref.get_usr() not in param_ids:
                fail(node, "reference outside kernel scope")


def emit_kernel(fn, source, tokens, context):
    if fn.result_type.kind != cx.TypeKind.VOID:
        fail(fn, "kernels must return void")
    params = list(fn.get_arguments())
    body = next((n for n in fn.get_children() if n.kind == cx.CursorKind.COMPOUND_STMT), None)
    if body is None:
        fail(fn, "kernel declarations require a definition")
    validate_body(body, params, context.functions)
    pointers, scalars, bindings, fields, locals_ = [], [], [], [], []
    offset, struct_align = 0, 1
    for index, param in enumerate(params):
        if not param.spelling:
            fail(param, "kernel parameters must be named")
        typ = param.type.get_canonical()
        if typ.kind == cx.TypeKind.POINTER:
            pointee = typ.get_pointee()
            if pointee.kind == cx.TypeKind.POINTER:
                fail(param, "pointer-to-pointer kernel parameters are unsupported")
            val = value_type(pointee, param)
            slot = len(pointers)
            const = pointee.is_const_qualified()
            bindings.append(f"device {'const ' if const else ''}{val.name}* {param.spelling} [[buffer({slot})]]")
            pointers.append({"name": param.spelling, "argument_index": index, "buffer": slot,
                             "type": val.name, "access": "read" if const else "read_write",
                             "alignment": val.alignment})
        else:
            val = value_type(typ, param)
            offset = align(offset, val.alignment)
            scalars.append({"name": param.spelling, "argument_index": index, "type": val.name,
                            "offset": offset, "size": val.size, "alignment": val.alignment})
            fields.append(f"    {val.name} {param.spelling};")
            # CUDA scalar arguments are mutable private values, not constant refs.
            locals_.append(f"    {val.name} {param.spelling} = __ludacc_args.{param.spelling};")
            offset += val.size
            struct_align = max(struct_align, val.alignment)
    if len(pointers) > 30:
        fail(fn, "v0 supports at most 30 pointer bindings")
    if offset > 4096:
        fail(fn, "scalar argument packet exceeds 4096 bytes")
    prelude = ""
    packet = None
    if scalars:
        struct_name = fn.spelling + "Args"
        prelude = f"struct {struct_name} {{\n" + "\n".join(fields) + "\n};\n\n"
        bindings.append(f"constant {struct_name}& __ludacc_args [[buffer({len(pointers)})]]")
        packet = {"type": struct_name, "buffer": len(pointers), "size": align(offset, struct_align),
                  "alignment": struct_align, "fields": scalars}
    edits, used = context.body_edits(fn, body, tokens)
    bindings.extend(context.shared_bindings())
    locals_.extend(context.hoisted_declarations())
    builtin_manifest = []
    for name, (var, attribute) in BUILTINS.items():
        if name in used:
            bindings.append(f"uint3 {var} [[{attribute}]]")
            builtin_manifest.append({"cuda": name, "metal": attribute})
    start, end = body.extent.start.offset, body.extent.end.offset
    result = source[start:end]
    for (a, b), replacement in sorted(edits.items(), reverse=True):
        result = result[:a-start] + replacement.encode() + result[b-start:]
    body_text = result.decode("utf-8")
    if locals_:
        body_text = "{\n" + "\n".join(locals_) + body_text[1:]
    msl = prelude + f"kernel void {fn.spelling}(\n    " + ",\n    ".join(bindings) + "\n) " + body_text + "\n"
    manifest = {"entry": fn.spelling, "pointers": pointers, "scalar_buffer": packet,
                "builtins": builtin_manifest, "dynamic_shared_alignment": 16 if context.dynamic else None,
                "required_simd_width": 32 if context.warp else None}
    if context.dynamic:
        manifest["dynamic_shared"] = {"buffer": 0, "size": "launch", "alignment": 16}
    return msl, manifest


def compile_file(path):
    """Return (MSL text, ABI JSON text), or raise CompileError; writes no files."""
    path = Path(path).resolve()
    source = path.read_bytes()
    include = Path(__file__).with_name("include").resolve()
    # Parse CUDA bodies in the host compilation pass: NVPTX rejects native
    # _Float16, while Metal supports it. Layout never depends on this host ABI.
    tu = cx.Index.create().parse(str(path), args=[
        "-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib",
        "-std=c++17", "-I", str(include), "-include", str(include / "compat.h"),
    ])
    tokens = list(tu.get_tokens(extent=tu.cursor.extent))
    check_tokens(tokens)
    nodes = [n for n in tu.cursor.get_children() if n.location.file and Path(n.location.file.name) == path]
    functions = [n for n in nodes if n.kind == cx.CursorKind.FUNCTION_DECL]
    check_recursion(functions)
    # Diagnose semantic pointer aliases even when source has no literal '**'.
    for fn in functions:
        if has_attr(fn, "CUDAGLOBAL_ATTR"):
            for p in fn.get_arguments():
                t = p.type.get_canonical()
                if t.kind == cx.TypeKind.POINTER and t.get_pointee().kind == cx.TypeKind.POINTER:
                    fail(p, "pointer-to-pointer kernel parameters are unsupported")
    for diagnostic in tu.diagnostics:
        if diagnostic.severity >= cx.Diagnostic.Error:
            fail(diagnostic, f"Clang: {diagnostic.spelling}")
    kernels = []
    for node in nodes:
        if node.kind == cx.CursorKind.FUNCTION_DECL and has_attr(node, "CUDAGLOBAL_ATTR"):
            kernels.append(node)
        elif node.kind == cx.CursorKind.FUNCTION_DECL and has_attr(node, "CUDADEVICE_ATTR"):
            if not node.is_definition():
                fail(node, "device helpers require definitions")
        else:
            fail(node, "only kernel and device helper definitions are supported (no aliases or globals)")
    if not kernels:
        raise CompileError(f"{path}:1:1: error: no __global__ kernel definitions found")
    names = [k.spelling for k in kernels]
    if len(set(names)) != len(names):
        fail(kernels[-1], "overloaded/duplicate kernel names are unsupported")
    from .analysis import Context, WARP_PRELUDE
    contexts = [Context(k, functions, source) for k in kernels]
    emitted = []
    for k, context in zip(kernels, contexts):
        metal, manifest = emit_kernel(k, source, tokens, context)
        emitted.append((context.emit_helpers(tokens) + metal, manifest))
    msl = "#include <metal_stdlib>\nusing namespace metal;\n\n" + (WARP_PRELUDE if any(c.warp for c in contexts) else "") + "\n".join(x[0] for x in emitted)
    abi = {"abi_version": 1, "compiler": "ludacc", "compiler_version": "0.0.1",
           "kernels": [x[1] for x in emitted]}
    return msl, json.dumps(abi, indent=2, sort_keys=True) + "\n"
