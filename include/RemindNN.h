/* RemindNN 1.0, Windows x64. No C++ ownership crosses this boundary.
   Sizes count elements, not bytes, unless a buffer is uint8_t. */
#pragma once
#include <stdint.h>
#if defined(REMINDNN_BUILD)
#define RNN_API __declspec(dllexport)
#else
#define RNN_API __declspec(dllimport)
#endif
#ifdef __cplusplus
extern "C" {
#endif

enum RNN_Status {
    RNN_OK=0, RNN_PENDING=1, RNN_INVALID=-1, RNN_FULL=-2, RNN_BUFFER=-3,
    RNN_CANCELLED=-4, RNN_STALE=-5, RNN_FAILED=-6, RNN_UNKNOWN=-7, RNN_BUSY=-8
};
enum RNN_Backend { RNN_CPU=0, RNN_CUDA=1 };
enum RNN_Capability {
    RNN_INFERENCE=1, RNN_TRAIN=2, RNN_GENETICS=4, RNN_CUDA_MODULE=8,
    RNN_GRAPH=16, RNN_XS=32, RNN_ASYNC=64
};
enum RNN_Reason { RNN_RUNNING=0,RNN_TARGET=1,RNN_PLATEAU=2,RNN_BUDGET=3,RNN_STOP=4,RNN_ERROR=5 };
enum RNN_Tensor { RNN_W=0,RNN_B=1,RNN_WX=2,RNN_WH=3,RNN_BX=4,RNN_BH=5 };
enum { RNN_METRICS=14, RNN_RECORD=10 };
RNN_API int RNN_GetAbiVersion(void); /* 10000 */
RNN_API int RNN_GetCapabilities(void); /* bit 8 = companion file present, not device health */
RNN_API int RNN_ProbeCuda(void); /* explicit optional device and ABI check */
RNN_API int64_t RNN_OpenSession(int steps,int features,int outputs,int capacity);
RNN_API int RNN_Close(int64_t session);

/* Graph is a UTF-8 sequence of Studio node lines, without the device line.
   Stage accepts SEQMODEL_V4 or V3 bytes. A stage operation returns a positive
   revision. Activation is explicit and uses that revision as a compare guard. */
RNN_API int64_t RNN_StageGraph(int64_t s,const uint8_t* graph,int bytes,int seed);
RNN_API int64_t RNN_Stage(int64_t s,const uint8_t* checkpoint,int bytes);
RNN_API int64_t RNN_StageBest(int64_t s,int64_t job);
RNN_API int RNN_Activate(int64_t s,int64_t revision);
RNN_API int64_t RNN_Rollback(int64_t s);
RNN_API int64_t RNN_ActiveVersion(int64_t s);
/* Read APIs return required element count, write only if capacity suffices.
   Version must be active, staged or previous. Text lengths exclude the NUL. */
RNN_API int RNN_Export(int64_t s,int64_t version,uint8_t* data,int bytes);
RNN_API int RNN_DescribeGraph(int64_t s,int64_t version,uint8_t* text,int bytes);
/* layer=number of hidden nodes means linear readout. Returns complete tensor
   length on a zero-capacity query, otherwise number of doubles copied. */
RNN_API int RNN_ReadTensor(int64_t s,int64_t version,int layer,int field,int offset,double* dst,int count);

/* Inputs are copied. Row-major [rows, steps, features], oldest first.
   Prediction takes a single row. The original origin and model ID are echoed. */
RNN_API int64_t RNN_Submit(int64_t s,int64_t origin,const double* x,int nx);
RNN_API int RNN_TryRead(int64_t s,int64_t job,double* out,int count,int* required,
                        int64_t* origin,int64_t* version);

/* [train rows, validation rows]. The caller must purge overlapping target
   intervals and reserve an independent test period. Both start from active
   weights with fresh optimizer state. epochs=0 allows target/plateau stopping. */
RNN_API int64_t RNN_StartFit(int64_t s,const double* x,int nx,const double* y,int ny,
    int train,int validation,int backend,int batch,double rate,int epochs,int patience,double target,int seed);
RNN_API int64_t RNN_StartEvolution(int64_t s,const double* x,int nx,const double* y,int ny,
    int train,int validation,int backend,int batch,double rate,int epochs,int patience,double target,int seed,
    int population,int generations,int workers,double mutation,int mutate_topology);
RNN_API int RNN_Poll(int64_t s,int64_t job);
RNN_API int RNN_Cancel(int64_t s,int64_t job);
RNN_API int RNN_Release(int64_t s,int64_t job);
/* generation, member, epoch, validation MSE, best MSE, LR, completed members,
   planned members, stop reason, history size, best generation/member/epoch, peak workers */
RNN_API int RNN_ReadMetrics(int64_t s,int64_t job,double* out,int count);
/* One record per epoch. first is a zero-based record index. Returns records.
   generation, member, epoch, validation MSE, best MSE, LR, parameters, parent, mate, shape changed */
RNN_API int RNN_History(int64_t s,int64_t job,int first,double* out,int count);
/* UTF-8 size incl. NUL. (0,0) reads the calling thread's last immediate error. */
RNN_API int RNN_GetJobError(int64_t s,int64_t job,uint8_t* text,int bytes);

/* Independent seven-state probability head. Decode gives [4,6] horizon-major.
   Loss takes four nondecreasing observed states in 0..6. Gradient is dL/dlogit. */
RNN_API int RNN_XSDecode(const double* logits,int n,double* prob,int count);
RNN_API int RNN_XSLoss(const double* logits,int n,const int* states,int ns,
                       double* gradient,int ng,double* loss);
#ifdef __cplusplus
}
#endif
