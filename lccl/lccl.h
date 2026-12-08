#ifndef LCCL_H
#define LCCL_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lcclComm* lcclComm_t;
typedef enum { LCCL_SUCCESS=0, LCCL_INVALID_ARGUMENT=1, LCCL_SYSTEM_ERROR=2,
               LCCL_TIMEOUT=3, LCCL_PEER_ERROR=4 } lcclResult_t;
typedef enum { LCCL_F32=0, LCCL_F16=1, LCCL_BF16=2 } lcclDataType_t;
typedef enum { LCCL_SUM=0, LCCL_AVG=1, LCCL_MAX=2 } lcclOp_t;
/* All ranks must issue matching blocking calls in the same order. Host buffers
 * must be contiguous. Exact send==recv is supported; partial overlap is not.
 * ReduceScatter has NCCL semantics: send contains nranks * recvcount elements.
 * AllGather outputs nranks * sendcount elements in rank order.
 * bootstrap is an IPv4 address/hostname:port; reserves port..port+nranks.
 * A failed communicator must be destroyed, not reused. */
lcclResult_t lcclCommInitRank(lcclComm_t*, int nranks, int rank,
                            const char* mesh_json_path_or_null, const char* bootstrap);
lcclResult_t lcclAllReduce(const void*, void*, size_t, lcclDataType_t, lcclOp_t, lcclComm_t);
lcclResult_t lcclAllGather(const void*, void*, size_t, lcclDataType_t, lcclComm_t);
lcclResult_t lcclReduceScatter(const void*, void*, size_t recvcount, lcclDataType_t, lcclOp_t, lcclComm_t);
lcclResult_t lcclBroadcast(const void*, void*, size_t, lcclDataType_t, int root, lcclComm_t);
lcclResult_t lcclBarrier(lcclComm_t);
lcclResult_t lcclCommDestroy(lcclComm_t);
const char* lcclGetErrorString(lcclResult_t);
#ifdef __cplusplus
}
#endif
#endif
