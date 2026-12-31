#property copyright "REMIND.CZ"
#property version "1.00"
#property script_show_inputs
#property description "Train a local next-close model on closed bars. Does not place orders."
#include "..\Include\RemindNN.mqh"
input int ClosedBars=4000;
input bool UseCUDA=false;
input bool Evolution=false;
input bool ReplaceExisting=false;
input int Patience=12;
input double TargetMSE=0.0;

bool FitAndSave(long s)
{
   if(ClosedBars<200 || ClosedBars>500000 || Patience<1 ||
      !MathIsValidNumber(TargetMSE) || TargetMSE<0) return false;
   string path=RNNMarketFile();
   if(FileIsExist(path) && !ReplaceExisting) {
      Print("File already exists. Set ReplaceExisting to update ",path);
      return false;
   }
   if(UseCUDA && RNN_ProbeCuda()!=0){Print(RNNMessage());return false;}
   double close[],x[],y[];
   // Konečnou cenu nulté svíčky mi broker milostivě sdělí, až z ní bude jednička.
   int n=CopyClose(_Symbol,_Period,1,ClosedBars,close);
   if(n<200){Print("Load at least 200 closed bars and try again.");return false;}
   int rows=n-REMIND_STEPS-1;
   int training=rows*4/5;
   // Leave one complete lookback between training and validation.
   int valid=rows-training-REMIND_STEPS-1;
   if(valid<10 || ArrayResize(x,(training+valid)*REMIND_STEPS)<0 ||
      ArrayResize(y,training+valid)<0) return false;
   for(int row=0;row<training+valid;row++) {
      int start=row+(row>=training?REMIND_STEPS+1:0);
      if(!RNNWindow(close,start,x,row*REMIND_STEPS)) return false;
      int k=start+REMIND_STEPS;
      if(close[k+1]<=0 || !MathIsValidNumber(close[k+1]))return false;
      y[row]=1000.0*MathLog(close[k+1]/close[k]);
   }
   uchar graph[];
   int bytes=StringToCharArray("GRU 12 linear 0 concat -1\nDense 8 tanh 0 concat 0",graph,0,-1,CP_UTF8)-1;
   long v=RNN_StageGraph(s,graph,bytes,2015);
   if(v<=0 || RNN_Activate(s,v)!=0){Print(RNNMessage());return false;}
   int backend=UseCUDA?RNN_CUDA:RNN_CPU;
   long job;
   if(Evolution)
      job=RNN_StartEvolution(s,x,ArraySize(x),y,ArraySize(y),training,valid,backend,64,
                             0.002,0,Patience,TargetMSE,2015,4,3,2,0.12,1);
   else
      job=RNN_StartFit(s,x,ArraySize(x),y,ArraySize(y),training,valid,backend,64,
                       0.002,0,Patience,TargetMSE,2015);
   if(job<=0){Print(RNNMessage());return false;}
   int status=RNN_PENDING;
   double info[RNN_METRICS];
   int last=-1;
   while(!IsStopped() && (status=RNN_Poll(s,job))==RNN_PENDING) {
      if(RNN_ReadMetrics(s,job,info,RNN_METRICS)==0 && (int)info[9]!=last) {
         last=(int)info[9];
         PrintFormat("GEN %.0f   NET %.0f   PASS %.0f   MSE %.8g   BEST %.8g   LR %.7g",
                     info[0],info[1],info[2],info[3],info[4],info[5]);
      }
      Sleep(150);
   }
   if(IsStopped()){RNN_Cancel(s,job);return false;}
   if(status!=RNN_OK){Print("Training failed. ",RNNMessage(s,job));return false;}
   if(RNN_ReadMetrics(s,job,info,RNN_METRICS)!=0)return false;
   v=RNN_StageBest(s,job);
   if(v<=0){Print(RNNMessage());return false;}
   RNN_Release(s,job);
   uchar model[];
   if(ArrayResize(model,1)<0)return false;
   int required=RNN_Export(s,v,model,0);
   if(required<=0 || ArrayResize(model,required)!=required ||
       RNN_Export(s,v,model,required)!=required)return false;
   string tmp=path+"."+IntegerToString(ChartID())+".part";
   int f=FileOpen(tmp,FILE_BIN|FILE_WRITE);
   if(f==INVALID_HANDLE)return false;
   uint written=FileWriteArray(f,model);
   FileClose(f);
   if(written!=(uint)required || !FileMove(tmp,0,path,ReplaceExisting?FILE_REWRITE:0)) {
      FileDelete(tmp);Print("Cannot publish ",path);return false;
   }
   double baseline=0;
   for(int i=training;i<training+valid;i++)baseline+=y[i]*y[i]/valid;
   PrintFormat("Validation MSE %.9g, unchanged close %.9g. Train %d / validation %d. Stop %.0f",
               info[4],baseline,training,valid,info[8]);
   if(info[4]>=baseline)Print("The candidate did not beat the unchanged close on validation.");
   Print("Saved MQL5\\Files\\",path,". Attach or reload RemindNN_Price to use it.");
   return true;
}
void OnStart()
{
   if(RNN_GetAbiVersion()!=10000){Print("Expected RemindNN 1.0");return;}
   long s=RNN_OpenSession(REMIND_STEPS,1,1,4);
   if(s<=0){Print(RNNMessage());return;}
   if(!FitAndSave(s))Print("No new model published.");
   RNN_Close(s);
}
