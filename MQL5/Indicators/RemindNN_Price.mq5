#property copyright "REMIND.CZ"
#property version "1.00"
#property description "Next close from a frozen RemindNN model. One point after each completed bar."
#property indicator_chart_window
#property indicator_buffers 1
#property indicator_plots 1
#property indicator_type1 DRAW_ARROW
#property indicator_color1 clrDeepSkyBlue
#property indicator_width1 2
#property indicator_label1 "RemindNN next close"
#include "..\Include\RemindNN.mqh"
double Forecast[];
long session=0,job=0,version=0;
datetime submitted=0;
double startClose=0;
int OnInit()
{
   if(RNN_GetAbiVersion()!=10000)return INIT_FAILED;
   SetIndexBuffer(0,Forecast,INDICATOR_DATA);
   ArraySetAsSeries(Forecast,true);
   PlotIndexSetInteger(0,PLOT_ARROW,159);
   PlotIndexSetDouble(0,PLOT_EMPTY_VALUE,EMPTY_VALUE);
   IndicatorSetString(INDICATOR_SHORTNAME,"RemindNN | "+_Symbol+" | +1");
   IndicatorSetInteger(INDICATOR_DIGITS,_Digits);
   string file=RNNMarketFile();
   int f=FileOpen(file,FILE_READ|FILE_BIN);
   if(f==INVALID_HANDLE){Print("Run RemindNN_Train first. Missing MQL5\\Files\\",file);return INIT_FAILED;}
   ulong size=FileSize(f);
   uchar data[];
   if(size<1 || size>335544320 || ArrayResize(data,(int)size)<0 || FileReadArray(f,data)!=(uint)size) {
      FileClose(f);Print("Invalid model file");return INIT_FAILED;
   }
   FileClose(f);
   session=RNN_OpenSession(REMIND_STEPS,1,1,3);
   if(session<=0)return INIT_FAILED;
   version=RNN_Stage(session,data,(int)size);
   if(version<=0 || RNN_Activate(session,version)!=0) {
      Print("Incompatible checkpoint. ",RNNMessage());return INIT_FAILED;
   }
   return EventSetMillisecondTimer(150)?INIT_SUCCEEDED:INIT_FAILED;
}
void OnDeinit(const int reason)
{
   EventKillTimer();
   if(session>0)RNN_Close(session);
}
int OnCalculate(const int rates_total,const int prev_calculated,const datetime &time[],
                const double &open[],const double &high[],const double &low[],const double &close[],
                const long &tick_volume[],const long &volume[],const int &spread[])
{
   if(prev_calculated==0) {ArrayInitialize(Forecast,EMPTY_VALUE);submitted=0;}
   if(rates_total<REMIND_STEPS+2)return 0;
   ArraySetAsSeries(time,true);
   if(time[1]!=submitted)Forecast[0]=EMPTY_VALUE;
   return rates_total;
}
void OnTimer()
{
   if(session<=0 || ArraySize(Forecast)<REMIND_STEPS+2)return;
   datetime origin=iTime(_Symbol,_Period,1);
   if(origin<=0)return;
   if(job>0) {
      double value[1];long stamp=0,revision=0;int need=0;
      int status=RNN_TryRead(session,job,value,1,need,stamp,revision);
      if(status==RNN_PENDING)return;
      // Tip na včerejšek si můžu zarámovat. Na dnešní svíčku ho kreslit nebudu.
      if(status==RNN_OK && stamp==(long)origin && revision==version && submitted==origin) {
         double price=startClose*MathExp(value[0]*0.001);
         if(price>0 && MathIsValidNumber(price)) {
            Forecast[0]=price;
            ChartRedraw();
         }
      } else if(status<0)Print("RemindNN prediction failed. ",RNNMessage(session,job));
      RNN_Release(session,job);
      job=0;
   }
   if(origin==submitted)return;
   double closes[],x[REMIND_STEPS];
   if(CopyClose(_Symbol,_Period,1,REMIND_STEPS+1,closes)!=REMIND_STEPS+1 ||
      iTime(_Symbol,_Period,1)!=origin || !RNNWindow(closes,0,x,0))return;
   job=RNN_Submit(session,(long)origin,x,REMIND_STEPS);
   if(job>0) {submitted=origin;startClose=closes[REMIND_STEPS];}
}
