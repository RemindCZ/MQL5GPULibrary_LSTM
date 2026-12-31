#ifndef REMINDNN_MQH
#define REMINDNN_MQH
#define RNN_CPU 0
#define RNN_CUDA 1
#define RNN_PENDING 1
#define RNN_OK 0
#define RNN_METRICS 14
#define RNN_RECORD 10
#import "RemindNN.dll"
int RNN_GetAbiVersion();
int RNN_GetCapabilities();
int RNN_ProbeCuda();
long RNN_OpenSession(int steps,int features,int outputs,int capacity);
int RNN_Close(long s);
long RNN_StageGraph(long s,const uchar &graph[],int bytes,int seed);
long RNN_Stage(long s,const uchar &model[],int bytes);
long RNN_StageBest(long s,long job);
int RNN_Activate(long s,long version);
long RNN_Rollback(long s);
long RNN_ActiveVersion(long s);
int RNN_Export(long s,long version,uchar &model[],int bytes);
int RNN_DescribeGraph(long s,long version,uchar &text[],int bytes);
int RNN_ReadTensor(long s,long version,int layer,int field,int offset,double &values[],int count);
long RNN_Submit(long s,long origin,const double &x[],int nx);
int RNN_TryRead(long s,long job,double &y[],int count,int &required,long &origin,long &version);
long RNN_StartFit(long s,const double &x[],int nx,const double &y[],int ny,int train,int validation,
                  int backend,int batch,double rate,int epochs,int patience,double target,int seed);
long RNN_StartEvolution(long s,const double &x[],int nx,const double &y[],int ny,int train,int validation,
                        int backend,int batch,double rate,int epochs,int patience,double target,int seed,
                        int population,int generations,int workers,double mutation,int mutate_topology);
int RNN_Poll(long s,long job);
int RNN_Cancel(long s,long job);
int RNN_Release(long s,long job);
int RNN_ReadMetrics(long s,long job,double &metrics[],int count);
int RNN_History(long s,long job,int first,double &records[],int count);
int RNN_GetJobError(long s,long job,uchar &text[],int bytes);
int RNN_XSDecode(const double &logits[],int n,double &prob[],int count);
int RNN_XSLoss(const double &logits[],int n,const int &states[],int ns,double &gradient[],int ng,double &loss);
#import

string RNNMessage(const long s=0,const long job_id=0)
{
   uchar text[1024];
   int n=RNN_GetJobError(s,job_id,text,ArraySize(text));
   if(n<1 || n>ArraySize(text)) return "RemindNN status "+IntegerToString(n);
   return CharArrayToString(text,0,n-1,CP_UTF8);
}
// One feature per closed bar. Training and chart use identical units.
#define REMIND_STEPS 16
string RNNMarketFile()
{
   return "RemindNN\\"+_Symbol+"-"+EnumToString(_Period)+"-r16.v4";
}
bool RNNWindow(const double &prices[],int offset,double &x[],int dst)
{
   for(int k=0;k<REMIND_STEPS;k++)
   {
      int i=offset+k;
      if(prices[i]<=0 || prices[i+1]<=0 || !MathIsValidNumber(prices[i]) ||
         !MathIsValidNumber(prices[i+1])) return false;
      x[dst+k]=1000.0*MathLog(prices[i+1]/prices[i]);
   }
   return true;
}
#endif
