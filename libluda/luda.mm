#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "luda.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct LudaDeviceRec { id<MTLDevice> metal; std::string name; };
struct LudaContextRec;
struct Owned { LudaContextRec *ctx = nullptr; bool live = true; };
struct LudaStreamRec : Owned {
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> batch;
    id<MTLComputeCommandEncoder> encoder;
    NSMutableArray<id<MTLCommandBuffer>> *pending = [NSMutableArray new];
    unsigned launches = 0;
    LUresult failure = LU_SUCCESS;
};
struct LudaContextRec {
    bool live = true;
    luDevice_t device;
    luStream_t def = nullptr;
    uint64_t commits = 0;
};
struct LudaModuleRec : Owned { id<MTLLibrary> library; NSDictionary *abi; };
struct LudaFunctionRec : Owned {
    luModule_t module;
    id<MTLComputePipelineState> pso;
    std::vector<std::string> names;
    std::vector<LudaArgInfo> args;
    size_t scalarSize = 0;
    unsigned pointerCount = 0, simd = 0;
    bool dynamic = false;
};
struct LudaEventRec : Owned {
    id<MTLSharedEvent> fence;
    id<MTLBuffer> marker;
    id<MTLCommandBuffer> recorded;
    uint64_t value = 0;
};
struct Allocation { luContext_t ctx; id<MTLBuffer> buffer; size_t size; };
static std::mutex mutex;
static bool initialized = false;
static thread_local luContext_t current = nullptr;
// Keep small handle tombstones until process exit: stale handles never alias new objects.
static std::vector<std::unique_ptr<LudaDeviceRec>> devices;
static std::vector<std::unique_ptr<LudaContextRec>> contexts;
static std::vector<std::unique_ptr<LudaStreamRec>> streams;
static std::vector<std::unique_ptr<LudaModuleRec>> modules;
static std::vector<std::unique_ptr<LudaFunctionRec>> functions;
static std::vector<std::unique_ptr<LudaEventRec>> events;
static std::map<LUdeviceptr, Allocation> allocations;
#define LOCK std::lock_guard<std::mutex> guard(mutex); @autoreleasepool

template<class T> static bool known(const std::vector<std::unique_ptr<T>> &pool, T *p) {
    return p && std::any_of(pool.begin(), pool.end(), [p](const auto &v) { return v.get() == p; });
}
static bool contextOK() { return known(contexts, current) && current->live; }
template<class T> static bool valid(const std::vector<std::unique_ptr<T>> &pool, T *p) {
    return known(pool, p) && p->live && contextOK() && p->ctx == current;
}
static luStream_t streamFor(luStream_t s) {
    if (!contextOK()) return nullptr;
    if (!s) s = current->def;
    return valid(streams, s) ? s : nullptr;
}
static LUresult reap(luStream_t s) {
    while (s->pending.count) {
        id<MTLCommandBuffer> cb = s->pending[0];
        if (cb.status < MTLCommandBufferStatusCompleted) break;
        if (cb.status == MTLCommandBufferStatusError) s->failure = LU_ERROR_LAUNCH_FAILED;
        [s->pending removeObjectAtIndex:0];
    }
    return s->failure;
}
static void closeEncoder(luStream_t s) {
    if (s->encoder) { [s->encoder endEncoding]; s->encoder = nil; }
}
static void commit(luStream_t s) {
    if (!s->batch) return;
    closeEncoder(s);
    [s->batch commit];
    [s->pending addObject:s->batch];
    ++s->ctx->commits;
    s->batch = nil;
    s->launches = 0;
    reap(s);
}
static LUresult sync(luStream_t s) {
    commit(s);
    for (id<MTLCommandBuffer> cb in s->pending) [cb waitUntilCompleted];
    return reap(s);
}
static LUresult syncContext() {
    LUresult result = LU_SUCCESS;
    for (const auto &s : streams) if (s->live && s->ctx == current) {
        LUresult r = sync(s.get()); if (r) result = r;
    }
    return result;
}
static luStream_t newStream(luContext_t ctx) {
    auto s = std::make_unique<LudaStreamRec>();
    s->ctx = ctx; s->queue = [ctx->device->metal newCommandQueue];
    if (!s->queue) return nullptr;
    auto p = s.get(); streams.push_back(std::move(s)); return p;
}
static Allocation *lookupAny(LUdeviceptr ptr, size_t n, size_t *offset = nullptr) {
    auto it = allocations.upper_bound(ptr);
    if (it == allocations.begin()) return nullptr;
    --it;
    size_t off = (size_t)(ptr - it->first);
    if (off >= it->second.size || n > it->second.size - off) return nullptr;
    if (offset) *offset = off;
    return &it->second;
}
static Allocation *lookup(LUdeviceptr ptr, size_t n, size_t *offset = nullptr) {
    auto a = lookupAny(ptr, n, offset);
    return a && a->ctx == current ? a : nullptr;
}
LUresult luInit(uint32_t flags) { LOCK {
    if (flags) return LU_ERROR_INVALID_VALUE;
    if (initialized) return LU_SUCCESS;
    for (id<MTLDevice> m in MTLCopyAllDevices()) {
        auto d = std::make_unique<LudaDeviceRec>(); d->metal = m; d->name = m.name.UTF8String;
        devices.push_back(std::move(d));
    }
    initialized = true; return LU_SUCCESS;
} }
LUresult luDeviceGetCount(int *n) { LOCK {
    if (!initialized) return LU_ERROR_NOT_INITIALIZED;
    if (!n) return LU_ERROR_INVALID_VALUE;
    *n = (int)devices.size(); return LU_SUCCESS;
} }
LUresult luDeviceGet(luDevice_t *d, int i) { LOCK {
    if (!initialized) return LU_ERROR_NOT_INITIALIZED;
    if (!d || i < 0 || (size_t)i >= devices.size()) return LU_ERROR_INVALID_VALUE;
    *d = devices[i].get(); return LU_SUCCESS;
} }
LUresult luDeviceGetName(const char **name, luDevice_t d) { LOCK {
    if (!known(devices, d)) return LU_ERROR_INVALID_DEVICE;
    if (!name) return LU_ERROR_INVALID_VALUE;
    *name = d->name.c_str(); return LU_SUCCESS;
} }
LUresult luDeviceGetAttribute(int *v, LUdeviceAttribute a, luDevice_t d) { LOCK {
    if (!known(devices, d)) return LU_ERROR_INVALID_DEVICE;
    if (!v) return LU_ERROR_INVALID_VALUE;
    MTLSize t = d->metal.maxThreadsPerThreadgroup;
    switch (a) {
    case LU_DEVICE_MAX_THREADS_PER_BLOCK: *v = (int)t.width; break;
    case LU_DEVICE_MAX_BLOCK_DIM_X: *v = (int)t.width; break;
    case LU_DEVICE_MAX_BLOCK_DIM_Y: *v = (int)t.height; break;
    case LU_DEVICE_MAX_BLOCK_DIM_Z: *v = (int)t.depth; break;
    case LU_DEVICE_MAX_GRID_DIM_X: case LU_DEVICE_MAX_GRID_DIM_Y: case LU_DEVICE_MAX_GRID_DIM_Z: *v = INT_MAX; break;
    case LU_DEVICE_MAX_SHARED_MEMORY_PER_BLOCK: *v = (int)d->metal.maxThreadgroupMemoryLength; break;
    case LU_DEVICE_UNIFIED_ADDRESSING: *v = d->metal.hasUnifiedMemory; break;
    // No public Metal SM count; total bytes cannot safely fit the int attribute ABI.
    default: return LU_ERROR_UNSUPPORTED;
    }
    return LU_SUCCESS;
} }
LUresult luCtxCreate(luContext_t *out, uint32_t flags, luDevice_t d) { LOCK {
    if (!known(devices, d)) return LU_ERROR_INVALID_DEVICE;
    if (!out || flags) return LU_ERROR_INVALID_VALUE;
    auto c = std::make_unique<LudaContextRec>(); c->device = d;
    c->def = newStream(c.get()); if (!c->def) return LU_ERROR_OUT_OF_MEMORY;
    current = c.get(); *out = current; contexts.push_back(std::move(c)); return LU_SUCCESS;
} }
LUresult luCtxSetCurrent(luContext_t c) { LOCK {
    if (c && (!known(contexts, c) || !c->live)) return LU_ERROR_INVALID_CONTEXT;
    current = c; return LU_SUCCESS;
} }
LUresult luCtxGetCurrent(luContext_t *c) { LOCK {
    if (!c) return LU_ERROR_INVALID_VALUE;
    *c = contextOK() ? current : nullptr; return LU_SUCCESS;
} }
LUresult luCtxDestroy(luContext_t c) { LOCK {
    if (!known(contexts, c) || !c->live) return LU_ERROR_INVALID_CONTEXT;
    luContext_t saved = current; current = c;
    LUresult r = syncContext();
    for (auto &s : streams) if (s->ctx == c) { s->live = false; s->queue = nil; s->pending = nil; }
    for (auto &e : events) if (e->ctx == c) { e->live = false; e->fence = nil; e->marker = nil; e->recorded = nil; }
    for (auto &f : functions) if (f->ctx == c) { f->live = false; f->pso = nil; }
    for (auto &m : modules) if (m->ctx == c) { m->live = false; m->library = nil; m->abi = nil; }
    for (auto it = allocations.begin(); it != allocations.end();) {
        if (it->second.ctx == c) it = allocations.erase(it); else ++it;
    }
    c->live = false; current = saved == c ? nullptr : saved; return r;
} }
LUresult luGetErrorString(LUresult r, const char **s) {
    if (!s) return LU_ERROR_INVALID_VALUE;
    switch (r) {
#define ERR(x) case x: *s = #x; return LU_SUCCESS
    ERR(LU_SUCCESS); ERR(LU_ERROR_INVALID_VALUE); ERR(LU_ERROR_OUT_OF_MEMORY);
    ERR(LU_ERROR_NOT_INITIALIZED); ERR(LU_ERROR_FILE_NOT_FOUND); ERR(LU_ERROR_INVALID_MODULE);
    ERR(LU_ERROR_INVALID_FUNCTION); ERR(LU_ERROR_INVALID_STREAM); ERR(LU_ERROR_PROFILING_DISABLED);
    ERR(LU_ERROR_UNSUPPORTED); ERR(LU_ERROR_INVALID_CONTEXT); ERR(LU_ERROR_INVALID_DEVICE);
    ERR(LU_ERROR_INVALID_EVENT); ERR(LU_ERROR_NOT_READY); ERR(LU_ERROR_LAUNCH_FAILED);
#undef ERR
    default: *s = "unknown LUresult"; return LU_ERROR_INVALID_VALUE;
    }
}

// Validate JSON types before invoking Foundation selectors; malformed metadata is an error.
static bool number(id obj, size_t *out) {
    if (![obj isKindOfClass:[NSNumber class]]) return false;
    double n = [obj doubleValue];
    if (!std::isfinite(n) || n < 0 || n > UINT32_MAX || n != std::floor(n)) return false;
    *out = (size_t)n; return true;
}
static bool dict(id x) { return [x isKindOfClass:[NSDictionary class]]; }
static bool array(id x) { return [x isKindOfClass:[NSArray class]]; }
static bool string(id x) { return [x isKindOfClass:[NSString class]] && [x length] > 0; }
static bool metadata(luFunction_t f, NSDictionary *k) {
    if (!dict(k) || !string(k[@"entry"]) || !array(k[@"pointers"])) return false;
    NSArray *ps = k[@"pointers"];
    id sb = k[@"scalar_buffer"];
    if (sb == [NSNull null]) sb = nil;
    if (sb && (!dict(sb) || !array(sb[@"fields"]))) return false;
    NSArray *fs = sb ? sb[@"fields"] : @[];
    size_t n = ps.count + fs.count;
    if (n > 256 || ps.count > 31) return false;
    f->args.resize(n); f->names.resize(n);
    std::vector<bool> seen(n, false);
    f->pointerCount = (unsigned)ps.count;
    size_t binding = 0;
    if (sb && (!number(sb[@"size"], &f->scalarSize) || !f->scalarSize || f->scalarSize > 4096 ||
               !number(sb[@"buffer"], &binding) || binding != ps.count || binding > 30)) return false;
    size_t previousOrdinal = 0;
    for (unsigned group = 0; group < 2; ++group) {
        NSArray *items = group ? fs : ps;
        for (NSUInteger i = 0; i < items.count; ++i) {
            id a = items[i]; size_t ordinal, align, size = sizeof(LUdeviceptr), offset = 0, bind = binding;
            if (!dict(a) || !string(a[@"name"]) || !number(a[@"argument_index"], &ordinal) || ordinal >= n || seen[ordinal] ||
                !number(a[@"alignment"], &align) || !align || (align & (align - 1))) return false;
            if (!group) {
                if (!number(a[@"buffer"], &bind) || bind != i || (i && ordinal <= previousOrdinal)) return false;
                previousOrdinal = ordinal;
            } else if (!number(a[@"size"], &size) || !size || !number(a[@"offset"], &offset) ||
                       offset % align || offset > f->scalarSize || size > f->scalarSize - offset) return false;
            seen[ordinal] = true;
            f->names[ordinal] = [a[@"name"] UTF8String];
            f->args[ordinal] = {nullptr, group ? LU_ARG_BYTES : LU_ARG_BUFFER, (uint32_t)ordinal,
                               (uint32_t)bind, (uint32_t)align, size, offset};
        }
    }
    for (size_t i = 0; i < n; ++i) {
        f->args[i].name = f->names[i].c_str();
        if (f->args[i].kind != LU_ARG_BYTES) continue;
        for (size_t j = 0; j < i; ++j) if (f->args[j].kind == LU_ARG_BYTES &&
            f->args[i].offset < f->args[j].offset + f->args[j].size &&
            f->args[j].offset < f->args[i].offset + f->args[i].size) return false;
    }
    id dynamic = k[@"dynamic_shared_alignment"];
    if (dynamic && dynamic != [NSNull null]) {
        size_t alignment; if (!number(dynamic, &alignment) || alignment != 16) return false;
        f->dynamic = true;
    }
    id simd = k[@"required_simd_width"];
    if (simd && simd != [NSNull null]) {
        size_t width; if (!number(simd, &width) || width != 32) return false;
        f->simd = (unsigned)width;
    }
    return true;
}
static NSDictionary *parseABI(NSData *data) {
    if (!data) return nil;
    id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr];
    size_t version;
    if (!dict(root) || !number(root[@"abi_version"], &version) || version != 1 || !array(root[@"kernels"])) return nil;
    NSMutableSet *names = [NSMutableSet new];
    for (id k in root[@"kernels"]) {
        LudaFunctionRec f;
        if (!metadata(&f, k) || [names containsObject:k[@"entry"]]) return nil;
        [names addObject:k[@"entry"]];
    }
    return root;
}
static LUresult saveModule(luModule_t *out, id<MTLLibrary> lib, NSDictionary *abi) {
    if (!lib || !abi) return LU_ERROR_INVALID_MODULE;
    auto m = std::make_unique<LudaModuleRec>(); m->ctx = current; m->library = lib; m->abi = abi;
    *out = m.get(); modules.push_back(std::move(m)); return LU_SUCCESS;
}
LUresult luModuleLoadData(luModule_t *out, const char *msl, const char *json) { LOCK {
    if (!contextOK()) return LU_ERROR_INVALID_CONTEXT;
    if (!out || !msl || !json) return LU_ERROR_INVALID_VALUE;
    *out = nullptr;
    NSDictionary *abi = parseABI([[NSString stringWithUTF8String:json] dataUsingEncoding:NSUTF8StringEncoding]);
    NSString *source = [NSString stringWithUTF8String:msl];
    if (!abi || !source) return LU_ERROR_INVALID_MODULE;
    NSError *error = nil;
    id<MTLLibrary> lib = [current->device->metal newLibraryWithSource:source options:nil error:&error];
    if (!lib) NSLog(@"libluda: %@", error);
    return saveModule(out, lib, abi);
} }
LUresult luModuleLoad(luModule_t *out, const char *path) { LOCK {
    if (!contextOK()) return LU_ERROR_INVALID_CONTEXT;
    if (!out || !path) return LU_ERROR_INVALID_VALUE;
    *out = nullptr;
    NSString *p = [NSString stringWithUTF8String:path];
    if (!p || ![[NSFileManager defaultManager] fileExistsAtPath:p]) return LU_ERROR_FILE_NOT_FOUND;
    NSData *data = [NSData dataWithContentsOfFile:[p stringByAppendingString:@".abi.json"]];
    if (!data) data = [NSData dataWithContentsOfFile:[[p stringByDeletingPathExtension] stringByAppendingString:@".abi.json"]];
    NSDictionary *abi = parseABI(data);
    if (!abi) return LU_ERROR_INVALID_MODULE;
    NSError *error = nil;
    id<MTLLibrary> lib = [current->device->metal newLibraryWithURL:[NSURL fileURLWithPath:p] error:&error];
    return saveModule(out, lib, abi);
} }
LUresult luModuleGetFunction(luFunction_t *out, luModule_t m, const char *name) { LOCK {
    if (!valid(modules, m)) return LU_ERROR_INVALID_MODULE;
    if (!out || !name) return LU_ERROR_INVALID_VALUE;
    *out = nullptr;
    NSString *entry = [NSString stringWithUTF8String:name];
    NSDictionary *meta = nil;
    for (NSDictionary *k in m->abi[@"kernels"]) if ([k[@"entry"] isEqual:entry]) { meta = k; break; }
    if (!meta) return LU_ERROR_INVALID_FUNCTION;
    id<MTLFunction> fn = [m->library newFunctionWithName:entry];
    if (!fn) return LU_ERROR_INVALID_FUNCTION;
    auto f = std::make_unique<LudaFunctionRec>(); f->ctx = current; f->module = m;
    if (!metadata(f.get(), meta)) return LU_ERROR_INVALID_MODULE;
    NSError *error = nil;
    f->pso = [current->device->metal newComputePipelineStateWithFunction:fn error:&error];
    if (!f->pso) { NSLog(@"libluda: %@", error); return LU_ERROR_INVALID_FUNCTION; }
    if (f->simd && f->pso.threadExecutionWidth != f->simd) return LU_ERROR_UNSUPPORTED;
    *out = f.get(); functions.push_back(std::move(f)); return LU_SUCCESS;
} }
LUresult luFunctionGetArgInfo(const LudaArgInfo **out, uint32_t *n, luFunction_t f) { LOCK {
    if (!valid(functions, f)) return LU_ERROR_INVALID_FUNCTION;
    if (!out || !n) return LU_ERROR_INVALID_VALUE;
    *out = f->args.data(); *n = (uint32_t)f->args.size(); return LU_SUCCESS;
} }
LUresult luFunctionDestroy(luFunction_t f) { LOCK {
    if (!valid(functions, f)) return LU_ERROR_INVALID_FUNCTION;
    f->live = false; f->pso = nil; return LU_SUCCESS;
} }
LUresult luModuleUnload(luModule_t m) { LOCK {
    if (!valid(modules, m)) return LU_ERROR_INVALID_MODULE;
    for (auto &f : functions) if (f->module == m) { f->live = false; f->pso = nil; }
    m->live = false; m->library = nil; m->abi = nil; return LU_SUCCESS;
} }
LUresult luMemAlloc(LUdeviceptr *out, size_t bytes) { LOCK {
    if (!contextOK()) return LU_ERROR_INVALID_CONTEXT;
    if (!out || !bytes) return LU_ERROR_INVALID_VALUE;
    *out = 0;
    if (bytes > current->device->metal.maxBufferLength) return LU_ERROR_OUT_OF_MEMORY;
    id<MTLBuffer> b = [current->device->metal newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) return LU_ERROR_OUT_OF_MEMORY;
    *out = (LUdeviceptr)(uintptr_t)b.contents;
    allocations.emplace(*out, Allocation{current, b, bytes}); return LU_SUCCESS;
} }
LUresult luMemFree(LUdeviceptr p) { LOCK {
    if (!contextOK()) return LU_ERROR_INVALID_CONTEXT;
    auto it = allocations.find(p);
    if (it == allocations.end() || it->second.ctx != current) return LU_ERROR_INVALID_VALUE;
    LUresult r = syncContext(); allocations.erase(it); return r;
} }
LUresult luMemcpy(void *dst, const void *src, size_t bytes, LUmemcpyKind kind, luStream_t stream) { LOCK {
    auto s = streamFor(stream); if (!s) return LU_ERROR_INVALID_STREAM;
    if ((!dst || !src) && bytes) return LU_ERROR_INVALID_VALUE;
    if (kind < LU_MEMCPY_DEFAULT || kind > LU_MEMCPY_DEVICE_TO_DEVICE) return LU_ERROR_INVALID_VALUE;
    auto dest = lookupAny((uintptr_t)dst, 0), source = lookupAny((uintptr_t)src, 0);
    if ((dest && dest->ctx != current) || (source && source->ctx != current)) return LU_ERROR_INVALID_CONTEXT;
    bool d = dest != nullptr, h = source != nullptr;
    if ((d && !lookup((uintptr_t)dst, bytes)) || (h && !lookup((uintptr_t)src, bytes))) return LU_ERROR_INVALID_VALUE;
    if ((kind == LU_MEMCPY_HOST_TO_DEVICE && !d) || (kind == LU_MEMCPY_DEVICE_TO_HOST && !h) ||
        (kind == LU_MEMCPY_DEVICE_TO_DEVICE && (!d || !h))) return LU_ERROR_INVALID_VALUE;
    LUresult r = sync(s); if (r) return r;
    if (bytes) std::memmove(dst, src, bytes); return LU_SUCCESS;
} }
LUresult luMemsetD8(LUdeviceptr dst, uint8_t value, size_t count, luStream_t stream) { LOCK {
    auto s = streamFor(stream); if (!s) return LU_ERROR_INVALID_STREAM;
    if (!lookup(dst, count)) return LU_ERROR_INVALID_VALUE;
    LUresult r = sync(s); if (r) return r;
    std::memset((void *)(uintptr_t)dst, value, count); return LU_SUCCESS;
} }
LUresult luMemGetInfo(size_t *freeBytes, size_t *totalBytes) { LOCK {
    if (!contextOK()) return LU_ERROR_INVALID_CONTEXT;
    if (!freeBytes || !totalBytes) return LU_ERROR_INVALID_VALUE;
    *totalBytes = current->device->metal.recommendedMaxWorkingSetSize;
    size_t used = current->device->metal.currentAllocatedSize;
    *freeBytes = used < *totalBytes ? *totalBytes - used : 0; return LU_SUCCESS;
} }
LUresult luLaunchKernel(luFunction_t f, LudaDim3 grid, LudaDim3 block, size_t shared,
                        luStream_t stream, void **params) { LOCK {
    if (!valid(functions, f)) return LU_ERROR_INVALID_FUNCTION;
    auto s = streamFor(stream); if (!s) return LU_ERROR_INVALID_STREAM;
    if (reap(s)) return s->failure;
    if (!grid.x || !grid.y || !grid.z || grid.x > INT_MAX || grid.y > INT_MAX || grid.z > INT_MAX ||
        !block.x || !block.y || !block.z) return LU_ERROR_INVALID_VALUE;
    MTLSize limit = current->device->metal.maxThreadsPerThreadgroup;
    size_t max = f->pso.maxTotalThreadsPerThreadgroup;
    if (block.x > limit.width || block.y > limit.height || block.z > limit.depth ||
        block.x > max || block.y > max / block.x || block.z > max / ((size_t)block.x * block.y)) return LU_ERROR_INVALID_VALUE;
    if (f->simd && (block.y != 1 || block.z != 1 || block.x % 32)) return LU_ERROR_INVALID_VALUE;
    size_t sharedLimit = current->device->metal.maxThreadgroupMemoryLength;
    if (shared > sharedLimit || (f->dynamic ? !shared : shared != 0)) return LU_ERROR_INVALID_VALUE;
    size_t rounded = (shared + 15) & ~(size_t)15;
    if (rounded > sharedLimit || f->pso.staticThreadgroupMemoryLength > sharedLimit - rounded) return LU_ERROR_INVALID_VALUE;
    if (!params && !f->args.empty()) return LU_ERROR_INVALID_VALUE;
    std::vector<uint8_t> scalar(f->scalarSize, 0);
    std::vector<Allocation *> buffers(f->pointerCount);
    std::vector<size_t> offsets(f->pointerCount);
    for (const auto &a : f->args) {
        if (!params[a.ordinal]) return LU_ERROR_INVALID_VALUE;
        if (a.kind == LU_ARG_BYTES) std::memcpy(scalar.data() + a.offset, params[a.ordinal], a.size);
        else {
            LUdeviceptr p; std::memcpy(&p, params[a.ordinal], sizeof(p));
            auto b = lookup(p, 1, &offsets[a.bindIndex]);
            if (!b || offsets[a.bindIndex] % a.align) return LU_ERROR_INVALID_VALUE;
            buffers[a.bindIndex] = b;
        }
    }
    if (!s->batch) s->batch = [s->queue commandBuffer];
    if (!s->batch) return LU_ERROR_OUT_OF_MEMORY;
    if (!s->encoder) s->encoder = [s->batch computeCommandEncoder];
    if (!s->encoder) return LU_ERROR_OUT_OF_MEMORY;
    [s->encoder setComputePipelineState:f->pso];
    for (unsigned i = 0; i < f->pointerCount; ++i)
        [s->encoder setBuffer:buffers[i]->buffer offset:offsets[i] atIndex:i];
    if (f->scalarSize) [s->encoder setBytes:scalar.data() length:f->scalarSize atIndex:f->pointerCount];
    if (f->dynamic) [s->encoder setThreadgroupMemoryLength:rounded atIndex:0];
    [s->encoder dispatchThreadgroups:MTLSizeMake(grid.x, grid.y, grid.z)
              threadsPerThreadgroup:MTLSizeMake(block.x, block.y, block.z)];
    [s->encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (++s->launches == 64) commit(s);
    return s->failure;
} }
LUresult luStreamCreate(luStream_t *out) { LOCK {
    if (!contextOK()) return LU_ERROR_INVALID_CONTEXT;
    if (!out) return LU_ERROR_INVALID_VALUE;
    *out = newStream(current); return *out ? LU_SUCCESS : LU_ERROR_OUT_OF_MEMORY;
} }
LUresult luStreamSynchronize(luStream_t stream) { LOCK {
    auto s = streamFor(stream); return s ? sync(s) : LU_ERROR_INVALID_STREAM;
} }
LUresult luStreamQuery(luStream_t stream) { LOCK {
    auto s = streamFor(stream); if (!s) return LU_ERROR_INVALID_STREAM;
    commit(s); LUresult r = reap(s);
    return r ? r : (s->pending.count ? LU_ERROR_NOT_READY : LU_SUCCESS);
} }
LUresult luStreamDestroy(luStream_t stream) { LOCK {
    if (!stream) return LU_ERROR_INVALID_STREAM;
    auto s = streamFor(stream); if (!s || s == current->def) return LU_ERROR_INVALID_STREAM;
    LUresult r = sync(s); s->live = false; s->queue = nil; s->pending = nil; return r;
} }
LUresult luStreamAddCallback(luStream_t s, void (*fn)(void *), void *data) {
    if (!fn) return LU_ERROR_INVALID_VALUE;
    LUresult r = luStreamSynchronize(s); if (r) return r;
    fn(data); return LU_SUCCESS;
}
LUresult luEventCreate(luEvent_t *out) { LOCK {
    if (!contextOK()) return LU_ERROR_INVALID_CONTEXT;
    if (!out) return LU_ERROR_INVALID_VALUE;
    *out = nullptr;
    auto e = std::make_unique<LudaEventRec>(); e->ctx = current;
    e->fence = [current->device->metal newSharedEvent];
    e->marker = [current->device->metal newBufferWithLength:4 options:MTLResourceStorageModeShared];
    if (!e->fence) return LU_ERROR_UNSUPPORTED;
    if (!e->marker) return LU_ERROR_OUT_OF_MEMORY;
    *out = e.get(); events.push_back(std::move(e)); return LU_SUCCESS;
} }
LUresult luEventRecord(luEvent_t e, luStream_t stream) { LOCK {
    if (!valid(events, e)) return LU_ERROR_INVALID_EVENT;
    auto s = streamFor(stream); if (!s) return LU_ERROR_INVALID_STREAM;
    // A new fence per recording avoids a later signal on another queue satisfying an old wait.
    id<MTLSharedEvent> fence = [current->device->metal newSharedEvent];
    if (!fence) return LU_ERROR_UNSUPPORTED;
    id<MTLBuffer> marker = [current->device->metal newBufferWithLength:4 options:MTLResourceStorageModeShared];
    if (!marker) return LU_ERROR_OUT_OF_MEMORY;
    commit(s);
    if (s->failure) return s->failure;
    s->batch = [s->queue commandBuffer];
    if (!s->batch) return LU_ERROR_OUT_OF_MEMORY;
    id<MTLBlitCommandEncoder> blit = [s->batch blitCommandEncoder];
    if (!blit) { s->batch = nil; return LU_ERROR_OUT_OF_MEMORY; }
    // Real GPU work gives the event boundary a timestamp even for an otherwise empty stream.
    [blit fillBuffer:marker range:NSMakeRange(0, 4) value:0];
    [blit endEncoding];
    e->fence = fence; e->marker = marker; e->value = 1;
    [s->batch encodeSignalEvent:e->fence value:e->value];
    e->recorded = s->batch; commit(s); return s->failure;
} }
LUresult luStreamWaitEvent(luStream_t stream, luEvent_t e, uint32_t flags) { LOCK {
    if (!valid(events, e)) return LU_ERROR_INVALID_EVENT;
    auto s = streamFor(stream); if (!s) return LU_ERROR_INVALID_STREAM;
    if (flags) return LU_ERROR_INVALID_VALUE;
    if (!e->recorded) return LU_SUCCESS;
    commit(s);
    if (s->failure) return s->failure;
    s->batch = [s->queue commandBuffer];
    if (!s->batch) return LU_ERROR_OUT_OF_MEMORY;
    [s->batch encodeWaitForEvent:e->fence value:e->value];
    commit(s); return s->failure;
} }
static LUresult eventStatus(luEvent_t e) {
    if (!e->recorded) return LU_ERROR_INVALID_VALUE;
    if (e->recorded.status == MTLCommandBufferStatusError) return LU_ERROR_LAUNCH_FAILED;
    return e->recorded.status == MTLCommandBufferStatusCompleted ? LU_SUCCESS : LU_ERROR_NOT_READY;
}
LUresult luEventSynchronize(luEvent_t e) { LOCK {
    if (!valid(events, e)) return LU_ERROR_INVALID_EVENT;
    if (!e->recorded) return LU_ERROR_INVALID_VALUE;
    [e->recorded waitUntilCompleted]; return eventStatus(e);
} }
LUresult luEventQuery(luEvent_t e) { LOCK {
    return valid(events, e) ? eventStatus(e) : LU_ERROR_INVALID_EVENT;
} }
LUresult luEventDestroy(luEvent_t e) { LOCK {
    if (!valid(events, e)) return LU_ERROR_INVALID_EVENT;
    e->live = false; e->recorded = nil; e->marker = nil; e->fence = nil; return LU_SUCCESS;
} }
LUresult luEventElapsedTime(float *ms, luEvent_t start, luEvent_t end) { LOCK {
    if (!valid(events, start) || !valid(events, end)) return LU_ERROR_INVALID_EVENT;
    if (!ms) return LU_ERROR_INVALID_VALUE;
    LUresult r = eventStatus(start); if (r) return r;
    r = eventStatus(end); if (r) return r;
    // Start marker's GPU start -> end marker's GPU end. The markers are blits, which can run on a different engine
    // than compute and finish after a short kernel; end-to-end of the two markers went negative on M3 Ultra.
    // This interval always contains the work between the events (upper bound, +marker cost of a few us).
    double a = start->recorded.GPUStartTime, b = end->recorded.GPUEndTime;
    if (!std::isfinite(a) || !std::isfinite(b) || a <= 0 || b <= 0 ||
        start->recorded.GPUStartTime <= 0 || end->recorded.GPUStartTime <= 0) return LU_ERROR_PROFILING_DISABLED;
    if (b < a) return LU_ERROR_INVALID_VALUE;
    *ms = (float)((b - a) * 1000); return LU_SUCCESS;
} }
LUresult luDebugGetCommandBufferCount(uint64_t *n) { LOCK {
    if (!contextOK()) return LU_ERROR_INVALID_CONTEXT;
    if (!n) return LU_ERROR_INVALID_VALUE;
    *n = current->commits; return LU_SUCCESS;
} }
