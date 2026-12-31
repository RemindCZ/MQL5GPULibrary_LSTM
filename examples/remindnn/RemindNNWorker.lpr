program RemindNNWorker;
{$mode objfpc}{$H+}
uses SysUtils, Classes, Math, RemindNN, MarketRows;

procedure CheckTest(S,V:Int64; Data:TWindows);
var
  Jobs:array[0..15] of Int64;
  Idx,At,N,Status,Size:Integer;
  Origin,Version:Int64;
  Value,Loss,Reference:Double;
  Started:QWord;
begin
  At:=0; Loss:=0; Reference:=0;
  while At<Length(Data.TestY) do begin
    N:=Min(Length(Data.TestY)-At,Length(Jobs));
    for Idx:=0 to N-1 do begin
      Jobs[Idx]:=RNN_Submit(S,At+Idx,@Data.TestX[(At+Idx)*Steps],Steps);
      if Jobs[Idx]<=0 then raise Exception.Create(RNNError);
    end;
    Started:=GetTickCount64;
    for Idx:=0 to N-1 do begin
      repeat
        Status:=RNN_TryRead(S,Jobs[Idx],@Value,1,Size,Origin,Version);
        if Status=RNN_PENDING then Sleep(1);
        if GetTickCount64-Started>60000 then raise Exception.Create('Inference timeout');
      until Status<>RNN_PENDING;
      if (Status<>0) or (Size<>1) or (Origin<>At+Idx) or (Version<>V) then
        raise Exception.Create('Invalid response or revision');
      Loss:=Loss+Sqr(Data.TestY[Origin]-Value);
      Reference:=Reference+Sqr(Data.TestY[Origin]);
      RNN_Release(S,Jobs[Idx]);
    end;
    Inc(At,N);
  end;
  WriteLn('test_first_target=',Data.TestDate,' test_rows=',At,' model_mse=',Loss/At:0:10,
    ' zero_return_mse=',Reference/At:0:10);
  if Reference>0 then WriteLn('relative_mse_improvement_pct=',(1-Loss/Reference)*100:0:6);
end;
procedure Main;
var S,J,V:Int64; Data:TWindows; Device,Limit,Status,Records:Integer; M:TRNNMetrics;
begin
  if (ParamCount<>5) or not ((ParamStr(3)='cpu') or (ParamStr(3)='cuda')) or
    not ((ParamStr(4)='fit') or (ParamStr(4)='evolve')) then
    raise Exception.Create('RemindNNWorker <MT5 bars.tsv> <new.v4> cpu|cuda fit|evolve <epoch ceiling or 0>');
  if FileExists(ParamStr(2)) then raise Exception.Create('Choose a new model path');
  Device:=Ord(ParamStr(3)='cuda');Limit:=StrToInt(ParamStr(5));
  Data:=TWindows.Create(ParamStr(1));
  try
    WriteLn(ParamStr(3),' ',ParamStr(4),' start=',Data.StartDate,' end=',Data.EndDate,' bars=',Data.PriceCount,
      ' train=',Data.TrainCount,' validation=',Data.ValidCount);
    S:=OpenGraph(DefaultNetwork);
    try
      J:=Data.BeginFit(S,Device,ParamStr(4)='evolve',Limit,8,0);
      Records:=-1;
      repeat
        Status:=RNN_Poll(S,J);
        if RNN_ReadMetrics(S,J,@M[0],Length(M))<>0 then raise Exception.Create('Metrics unavailable');
        if Records<>Round(M[9]) then begin
          Records:=Round(M[9]);
          WriteLn('generation=',M[0]:0:0,' member=',M[1]:0:0,' epoch=',M[2]:0:0,
                  ' validation=',M[3]:0:9,' best=',M[4]:0:9,' rate=',M[5]:0:8);
          Flush(Output);
        end;
        if Status=RNN_PENDING then Sleep(100);
      until Status<>RNN_PENDING;
      if Status<>RNN_OK then raise Exception.Create(RNNError(S,J));
      V:=RNN_StageBest(S,J);
      if (V<=0) or (RNN_Activate(S,V)<>0) then raise Exception.Create(RNNError);
      WriteLn('best_gen=',M[10]:0:0,' best_member=',M[11]:0:0,' best_epoch=',M[12]:0:0,
              ' validation_reference=',Data.ValidReference:0:9,' stop=',M[8]:0:0);
      RNN_Release(S,J);
      CheckTest(S,V,Data);
      SaveVersion(S,V,ParamStr(2));
    finally RNN_Close(S);end;
  finally Data.Free;end;
end;
begin
  try Main;
  except on E:Exception do begin WriteLn(StdErr,E.Message);Halt(1);end;end;
end.
