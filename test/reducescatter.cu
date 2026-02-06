// ReduceScatter engine plugin (nccl-test)
#include "common.h"
#include "verifiable.h"

static void reducescatter_getBuffSize(size_t *sendBytes, size_t *recvBytes,
                                      size_t countBytes, int nranks,
                                      size_t typeSize) {
  (void)typeSize;
  *sendBytes = countBytes * (size_t)nranks;
  *recvBytes = countBytes;
}

static void reducescatter_initData(threadArgs_t *args, int root, DataType type,
                                   RedOp op, int in_place) {
  (void)op;
  verifiable_init_reducescatter(args, root, type, in_place);
}

static void reducescatter_runTest(threadArgs_t *args, int root, DataType type,
                                  RedOp op, const void *sendbuff,
                                  void *recvbuff, hipStream_t stream) {
  (void)root;
  ncclDataType_t nccl_type = toNcclType(type);
  ncclRedOp_t nccl_op = (op == OP_SUM) ? ncclSum : ncclSum;
  NCCLCHECK(ncclReduceScatter(sendbuff, recvbuff, args->count, nccl_type,
                              nccl_op, args->comm, stream));
}

static void reducescatter_getBw(size_t sendBytes, size_t recvBytes, int nranks,
                                double timeSec, double *algbw,
                                double *busbw) {
  (void)sendBytes;
  (void)nranks;
  if (timeSec <= 0.0) {
    *algbw = 0.0;
    *busbw = 0.0;
    return;
  }
  double bytes = (double)recvBytes;
  *algbw = bytes / timeSec / 1e9;
  *busbw = *algbw;
}

static int reducescatter_checkData(threadArgs_t *args, int root, DataType type,
                                   RedOp op, int in_place) {
  (void)op;
  (void)in_place;
  return verifiable_check_reducescatter(args, root, type);
}

static size_t reducescatter_getInplaceOffset(size_t sendBytes, size_t recvBytes,
                                             int nranks, int rank) {
  (void)sendBytes;
  (void)recvBytes;
  (void)nranks;
  (void)rank;
  return 0;
}

testEngine_t ncclTestEngine = {
    .name = "reducescatter",
    .defaultSizeBytes = (1 << 18) * sizeof(float),
    .supportsInplace = 0,
    .defaultType = DATA_FLOAT32,
    .defaultTypeName = "float32",
    .defaultOp = OP_SUM,
    .defaultOpName = "sum",
    .defaultRoot = 0,
    .countMode = COUNT_FROM_RECV,
    .getBuffSize = reducescatter_getBuffSize,
    .initData = reducescatter_initData,
    .runTest = reducescatter_runTest,
    .getInplaceOffset = reducescatter_getInplaceOffset,
    .getBw = reducescatter_getBw,
    .checkData = reducescatter_checkData,
};
