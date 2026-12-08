#ifndef LUDA_H
#define LUDA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct LudaDeviceRec *luDevice_t;
typedef struct LudaContextRec *luContext_t;
typedef struct LudaModuleRec *luModule_t;
typedef struct LudaFunctionRec *luFunction_t;
typedef struct LudaStreamRec *luStream_t;
typedef struct LudaEventRec *luEvent_t;
typedef uint64_t LUdeviceptr;
typedef enum {
    LU_SUCCESS = 0, LU_ERROR_INVALID_VALUE = -1, LU_ERROR_OUT_OF_MEMORY = -2,
    LU_ERROR_NOT_INITIALIZED = -3, LU_ERROR_FILE_NOT_FOUND = -4,
    LU_ERROR_INVALID_MODULE = -5, LU_ERROR_INVALID_FUNCTION = -6,
    LU_ERROR_INVALID_STREAM = -7, LU_ERROR_PROFILING_DISABLED = -8,
    LU_ERROR_UNSUPPORTED = -9, LU_ERROR_INVALID_CONTEXT = -10,
    LU_ERROR_INVALID_DEVICE = -11, LU_ERROR_INVALID_EVENT = -12,
    LU_ERROR_NOT_READY = -13, LU_ERROR_LAUNCH_FAILED = -14
} LUresult;
typedef enum {
    LU_DEVICE_NAME = 0, LU_DEVICE_MULTIPROCESSOR_COUNT,
    LU_DEVICE_MAX_THREADS_PER_MULTIPROCESSOR, LU_DEVICE_MAX_THREADS_PER_BLOCK,
    LU_DEVICE_MAX_BLOCK_DIM_X, LU_DEVICE_MAX_BLOCK_DIM_Y, LU_DEVICE_MAX_BLOCK_DIM_Z,
    LU_DEVICE_MAX_GRID_DIM_X, LU_DEVICE_MAX_GRID_DIM_Y, LU_DEVICE_MAX_GRID_DIM_Z,
    LU_DEVICE_MAX_SHARED_MEMORY_PER_BLOCK, LU_DEVICE_TOTAL_MEMORY,
    LU_DEVICE_UNIFIED_ADDRESSING
} LUdeviceAttribute;
typedef struct { uint32_t x, y, z; } LudaDim3;
typedef enum { LU_MEMCPY_DEFAULT, LU_MEMCPY_HOST_TO_DEVICE,
               LU_MEMCPY_DEVICE_TO_HOST, LU_MEMCPY_DEVICE_TO_DEVICE } LUmemcpyKind;
typedef enum { LU_ARG_BUFFER, LU_ARG_BYTES } LUargKind;
typedef struct {
    const char *name;
    LUargKind kind;
    uint32_t ordinal, bindIndex, align;
    size_t size, offset; /* offset within packed scalar buffer; zero for pointers */
} LudaArgInfo;

LUresult luInit(uint32_t flags);
LUresult luDeviceGetCount(int *count);
LUresult luDeviceGet(luDevice_t *device, int ordinal);
LUresult luDeviceGetAttribute(int *value, LUdeviceAttribute attr, luDevice_t device);
LUresult luDeviceGetName(const char **name, luDevice_t device);
LUresult luCtxCreate(luContext_t *ctx, uint32_t flags, luDevice_t device);
LUresult luCtxDestroy(luContext_t ctx);
LUresult luCtxSetCurrent(luContext_t ctx); /* NULL clears this thread's context */
LUresult luCtxGetCurrent(luContext_t *ctx);
LUresult luGetErrorString(LUresult error, const char **text);
/* Strings are UTF-8, NUL terminated. ABI is ludacc ABI version 1.
 * luModuleLoad reads path + ".abi.json" (or replaces .metallib with .abi.json).
 * No offline compiler is required by luModuleLoadData. */
LUresult luModuleLoadData(luModule_t *module, const char *msl, const char *abi_json);
LUresult luModuleLoad(luModule_t *module, const char *path);
LUresult luModuleUnload(luModule_t module);
LUresult luModuleGetFunction(luFunction_t *function, luModule_t module, const char *name);
LUresult luFunctionGetArgInfo(const LudaArgInfo **info, uint32_t *count, luFunction_t function);
LUresult luFunctionDestroy(luFunction_t function);
LUresult luMemAlloc(LUdeviceptr *ptr, size_t bytes);
LUresult luMemFree(LUdeviceptr ptr);
/* Copies and memset are synchronous host operations, ordered after stream work.
 * DEFAULT infers direction from the allocation registry; overlapping copies use memmove. */
LUresult luMemcpy(void *dst, const void *src, size_t bytes, LUmemcpyKind kind, luStream_t stream);
LUresult luMemsetD8(LUdeviceptr dst, uint8_t value, size_t count, luStream_t stream);
/* Working-set budget minus process Metal allocations, not global free VRAM. */
LUresult luMemGetInfo(size_t *freeBytes, size_t *totalBytes);
/* params[i] points to a LUdeviceptr or scalar value in CUDA argument order.
 * Values are copied during encoding. grid is a count of blocks. */
LUresult luLaunchKernel(luFunction_t function, LudaDim3 grid, LudaDim3 block,
                        size_t sharedBytes, luStream_t stream, void **params);
LUresult luStreamCreate(luStream_t *stream);
LUresult luStreamSynchronize(luStream_t stream);
LUresult luStreamQuery(luStream_t stream); /* commits an open batch */
LUresult luStreamDestroy(luStream_t stream);
LUresult luStreamWaitEvent(luStream_t stream, luEvent_t event, uint32_t flags);
/* Callback completes once after earlier stream work; v0 blocks the caller.
 * Callback runs outside the library lock and may call libluda. */
LUresult luStreamAddCallback(luStream_t stream, void (*callback)(void *), void *userData);
LUresult luEventCreate(luEvent_t *event);
LUresult luEventRecord(luEvent_t event, luStream_t stream);
LUresult luEventSynchronize(luEvent_t event);
LUresult luEventQuery(luEvent_t event);
LUresult luEventDestroy(luEvent_t event);
/* GPU end timestamps of recorded boundary command buffers, in milliseconds.
 * Events must be recorded and complete; absent timestamps => PROFILING_DISABLED. */
LUresult luEventElapsedTime(float *milliseconds, luEvent_t start, luEvent_t end);
/* Per-current-context cumulative committed command buffers (including event markers). */
LUresult luDebugGetCommandBufferCount(uint64_t *count);
#ifdef __cplusplus
}
#endif
#endif
