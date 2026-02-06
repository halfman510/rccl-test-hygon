// Gather engine plugin (nccl-test)
#include "common.h"
#include "verifiable.h"

static void gather_getBuffSize(size_t *sendBytes, size_t *recvBytes,
                               size_t countBytes, int nranks,
                               size_t typeSize) {
  (void)typeSize;
  *sendBytes = countBytes;
  *recvBytes = countBytes * (size_t)nranks;
}

static void gather_initData(threadArgs_t *args, int root, DataType type,
                            RedOp op, int in_place) {
  (void)op;
  verifiable_init_gather(args, root, type, in_place);
}

static void gather_runTest(threadArgs_t *args, int root, DataType type,
                           RedOp op, const void *sendbuff, void *recvbuff,
                           musaStream_t stream) {
  (void)op;
  ncclDataType_t nccl_type = toNcclType(type);
  NCCLCHECK(ncclGather(sendbuff, recvbuff, args->count, nccl_type, root,
                       args->comm, stream));
}

static void gather_getBw(size_t sendBytes, size_t recvBytes, int nranks,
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

static int gather_checkData(threadArgs_t *args, int root, DataType type,
                            RedOp op, int in_place) {
  (void)op;
  (void)in_place;
  return verifiable_check_gather(args, root, type);
}

static size_t gather_getInplaceOffset(size_t sendBytes, size_t recvBytes,
                                      int nranks, int rank) {
  (void)recvBytes;
  (void)nranks;
  (void)rank;
  return sendBytes;
}

testEngine_t ncclTestEngine = {
    .name = "gather",
    .defaultSizeBytes = (1 << 18) * sizeof(float),
    .supportsInplace = 0,
    .defaultType = DATA_FLOAT32,
    .defaultTypeName = "float32",
    .defaultOp = OP_NONE,
    .defaultOpName = "none",
    .defaultRoot = 0,
    .countMode = COUNT_FROM_SEND,
    .getBuffSize = gather_getBuffSize,
    .initData = gather_initData,
    .runTest = gather_runTest,
    .getInplaceOffset = gather_getInplaceOffset,
    .getBw = gather_getBw,
    .checkData = gather_checkData,
};
