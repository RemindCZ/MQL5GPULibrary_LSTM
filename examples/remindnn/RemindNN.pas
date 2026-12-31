unit RemindNN;
{$mode objfpc}{$H+}
interface
uses SysUtils;
const
  RnnDll = 'RemindNN.dll';
  RNN_CPU = 0; RNN_CUDA = 1;
  RNN_OK = 0; RNN_PENDING = 1; RNN_INVALID = -1; RNN_FULL = -2;
  RNN_BUFFER = -3; RNN_CANCELLED = -4; RNN_STALE = -5;
  RNN_FAILED = -6; RNN_UNKNOWN = -7; RNN_BUSY = -8;
  RNN_TARGET = 1; RNN_PLATEAU = 2; RNN_BUDGET = 3;
  RNN_METRICS = 14; RNN_RECORD = 10;
type
  TRNNMetrics = array[0..RNN_METRICS-1] of Double;
  TRNNData = array of Double;
  TRNNBytes = array of Byte;
function RNN_GetAbiVersion: LongInt; cdecl; external RnnDll;
function RNN_GetCapabilities: LongInt; cdecl; external RnnDll;
function RNN_ProbeCuda: LongInt; cdecl; external RnnDll;
function RNN_OpenSession(Steps,Features,Outputs,Capacity:LongInt): Int64; cdecl; external RnnDll;
function RNN_Close(S:Int64): LongInt; cdecl; external RnnDll;
function RNN_StageGraph(S:Int64; Graph:PByte; Bytes,Seed:LongInt): Int64; cdecl; external RnnDll;
function RNN_Stage(S:Int64; Data:PByte; Bytes:LongInt): Int64; cdecl; external RnnDll;
function RNN_StageBest(S,Job:Int64): Int64; cdecl; external RnnDll;
function RNN_Activate(S,Revision:Int64): LongInt; cdecl; external RnnDll;
function RNN_Rollback(S:Int64): Int64; cdecl; external RnnDll;
function RNN_ActiveVersion(S:Int64): Int64; cdecl; external RnnDll;
function RNN_Export(S,Revision:Int64; Data:PByte; Bytes:LongInt): LongInt; cdecl; external RnnDll;
function RNN_DescribeGraph(S,Revision:Int64; Data:PByte; Bytes:LongInt): LongInt; cdecl; external RnnDll;
function RNN_ReadTensor(S,Revision:Int64; Layer,Field,Offset:LongInt; Dst:PDouble; Count:LongInt): LongInt; cdecl; external RnnDll;
function RNN_Submit(S,Origin:Int64; X:PDouble; NX:LongInt): Int64; cdecl; external RnnDll;
function RNN_TryRead(S,Job:Int64; Y:PDouble; Count:LongInt; out Needed:LongInt;
  out Origin,Revision:Int64): LongInt; cdecl; external RnnDll;
function RNN_StartFit(S:Int64; X:PDouble; NX:LongInt; Y:PDouble; NY,Train,Validation,Backend,Batch:LongInt;
  Rate:Double; Epochs,Patience:LongInt; Target:Double; Seed:LongInt): Int64; cdecl; external RnnDll;
function RNN_StartEvolution(S:Int64; X:PDouble; NX:LongInt; Y:PDouble; NY,Train,Validation,Backend,Batch:LongInt;
  Rate:Double; Epochs,Patience:LongInt; Target:Double; Seed,Population,Generations,Workers:LongInt;
  Mutation:Double; MutateTopology:LongInt): Int64; cdecl; external RnnDll;
function RNN_Poll(S,Job:Int64): LongInt; cdecl; external RnnDll;
function RNN_Cancel(S,Job:Int64): LongInt; cdecl; external RnnDll;
function RNN_Release(S,Job:Int64): LongInt; cdecl; external RnnDll;
function RNN_ReadMetrics(S,Job:Int64; Data:PDouble; Count:LongInt): LongInt; cdecl; external RnnDll;
function RNN_History(S,Job:Int64; First:LongInt; Data:PDouble; Count:LongInt): LongInt; cdecl; external RnnDll;
function RNN_GetJobError(S,Job:Int64; Text:PByte; Bytes:LongInt): LongInt; cdecl; external RnnDll;
function RNN_XSDecode(Logits:PDouble; N:LongInt; Prob:PDouble; Count:LongInt): LongInt; cdecl; external RnnDll;
function RNN_XSLoss(Logits:PDouble; N:LongInt; States:PLongInt; NS:LongInt;
  Gradient:PDouble; NG:LongInt; out Loss:Double): LongInt; cdecl; external RnnDll;

function RNNError(S:Int64=0; Job:Int64=0): UTF8String;
function RNNCheckpoint(S,Revision:Int64):TRNNBytes;
function RNNGraph(S,Revision:Int64):UTF8String;
implementation
function RNNError(S:Int64; Job:Int64):UTF8String;
var Buf:array[0..1023] of Byte;
begin
  FillChar(Buf,SizeOf(Buf),0);
  RNN_GetJobError(S,Job,@Buf[0],Length(Buf));
  Result:=PAnsiChar(@Buf[0]);
end;
function RNNCheckpoint(S,Revision:Int64):TRNNBytes;
var N:LongInt;
begin
  Result:=nil;
  N:=RNN_Export(S,Revision,nil,0);
  if N<=0 then raise Exception.Create(RNNError);
  SetLength(Result,N);
  if RNN_Export(S,Revision,@Result[0],N)<>N then raise Exception.Create(RNNError);
end;
function RNNGraph(S,Revision:Int64):UTF8String;
var N:LongInt;
begin
  N:=RNN_DescribeGraph(S,Revision,nil,0);
  if N<=0 then raise Exception.Create(RNNError);
  SetLength(Result,N);
  if RNN_DescribeGraph(S,Revision,@Result[1],N)<>N then raise Exception.Create(RNNError);
end;
end.
