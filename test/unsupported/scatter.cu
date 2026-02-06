// Scatter engine plugin (nccl-test)
#include "common.h"
#include "verifiable.h"

static void scatter_getBuffSize(size_t *sendBytes, size_t *recvBytes,
                                size_t countBytes, int nranks,
                                size_t typeSize) {
  (void)typeSize;
  *sendBytes = countBytes * (size_t)nranks;
  *recvBytes = countBytes;
}

static void scatter_initData(threadArgs_t *args, int root, DataType type,
                             RedOp op, int in_place) {
  (void)op;
  verifiable_init_scatter(args, root, type, in_place);
}

static void scatter_runTest(threadArgs_t *args, int root, DataType type,
                            RedOp op, const void *sendbuff, void *recvbuff,
                            musaStream_t stream) {
  (void)op;
  ncclDataType_t nccl_type = toNcclType(type);
  NCCLCHECK(
      ncclScatter(sendbuff, recvbuff, args->count, nccl_type, root, args->comm,
                  stream));
}

static void scatter_getBw(size_t sendBytes, size_t recvBytes, int nranks,
                          double timeSec, double *algbw, double *busbw) {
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

static int scatter_checkData(threadArgs_t *args, int root, DataType type,
                             RedOp op, int in_place) {
  (void)op;
  (void)in_place;
  return verifiable_check_scatter(args, root, type);
}

static size_t scatter_getInplaceOffset(size_t sendBytes, size_t recvBytes,
                                       int nranks, int rank) {
  (void)sendBytes;
  (void)recvBytes;
  (void)nranks;
  (void)rank;
  return 0;
}

testEngine_t ncclTestEngine = {
    .name = "scatter",
    .defaultSizeBytes = (1 << 18) * sizeof(float),
    .supportsInplace = 0,
    .defaultType = DATA_FLOAT32,
    .defaultTypeName = "float32",
    .defaultOp = OP_NONE,
    .defaultOpName = "none",
    .defaultRoot = 0,
    .countMode = COUNT_FROM_RECV,
    .getBuffSize = scatter_getBuffSize,
    .initData = scatter_initData,
    .runTest = scatter_runTest,
    .getInplaceOffset = scatter_getInplaceOffset,
    .getBw = scatter_getBw,
    .checkData = scatter_checkData,
};
