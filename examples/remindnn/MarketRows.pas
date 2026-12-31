unit MarketRows;
{$mode objfpc}{$H+}
interface
uses Classes, SysUtils, Math, RemindNN;
const
  Steps = 16;
  DefaultNetwork = 'GRU 12 linear 0 concat -1'+LineEnding+'Dense 8 tanh 0 concat 0';
type
  TWindows = class
    X,Y,TestX,TestY:TRNNData;
    TrainCount,ValidCount,PriceCount:Integer;
    ValidReference:Double;
    StartDate,EndDate,TestDate:string;
    constructor Create(const FileName:string);
    function BeginFit(S:Int64; Device:Integer; Evolve:Boolean; Epochs,Patience:Integer; Target:Double):Int64;
  end;
function OpenGraph(const Graph:UTF8String):Int64;
procedure SaveVersion(S,V:Int64; const Path:string);
implementation
constructor TWindows.Create(const FileName:string);
var
  Prices:TRNNData;
  Dates,Lines,Fields:TStringList;
  Fmt:TFormatSettings;
  I,J,A,B,K,Total,TestCount,Column:Integer;
  Value:Double;
  Delim:Char;
  Stamp,Last:string;
  procedure BuildWindow(Start,Dest:Integer;var Inputs,Labels:TRNNData);
  var T:Integer;
  begin
    for T:=0 to Steps-1 do
      Inputs[Dest*Steps+T]:=1000*Ln(Prices[Start+T+1]/Prices[Start+T]);
    Labels[Dest]:=1000*Ln(Prices[Start+Steps+1]/Prices[Start+Steps]);
  end;
begin
  inherited Create;
  Fmt:=DefaultFormatSettings;Fmt.DecimalSeparator:='.';Fmt.ThousandSeparator:=#0;
  Lines:=TStringList.Create;Fields:=TStringList.Create;Dates:=TStringList.Create;
  try
    Lines.LoadFromFile(FileName);
    if (Lines.Count<250) or (Lines.Count>500001) then
      raise Exception.Create('Expected 250 to 500000 closed MT5 bars');
    Delim:=#9;
    if Pos(#9,Lines[0])=0 then begin Delim:=',';if Pos(';',Lines[0])>0 then Delim:=';';end;
    Fields.StrictDelimiter:=True;Fields.Delimiter:=Delim;Fields.DelimitedText:=Lines[0];
    Column:=Fields.IndexOf('<CLOSE>');
    if Column<0 then Column:=Fields.IndexOf('close');
    if Column<1 then raise Exception.Create('Missing MT5 CLOSE column');
    SetLength(Prices,Lines.Count);
    Last:='';
    for I:=1 to Lines.Count-1 do begin
      if Trim(Lines[I])='' then Continue;
      Fields.DelimitedText:=Lines[I];
      if (Fields.Count<=Column) or not TryStrToFloat(Fields[Column],Value,Fmt) or
        IsNan(Value) or IsInfinite(Value) or (Value<=0) then
          raise Exception.CreateFmt('Invalid close in row %d',[I+1]);
      Stamp:=Trim(Fields[0]);
      if Column=5 then Stamp:=Stamp+' '+Trim(Fields[1]);
      if Stamp<=Last then raise Exception.CreateFmt('Unordered timestamps at row %d',[I+1]);
      Last:=Stamp;Prices[PriceCount]:=Value;Dates.Add(Stamp);Inc(PriceCount);
    end;
    if PriceCount<250 then raise Exception.Create('Insufficient history');
    // Keep all features and labels of a window in the same chronological block.
    // Nejdřív rozdělím svíčky, pak z nich dělám okna. Jinak si síť na písemku přinese tahák ode mě.
    A:=PriceCount*3 div 5;B:=PriceCount*4 div 5;
    TrainCount:=A-Steps-1;ValidCount:=B-A-Steps-1;TestCount:=PriceCount-B-Steps-1;
    StartDate:=Dates[0];EndDate:=Dates[PriceCount-1];TestDate:=Dates[B+Steps+1];
    Total:=TrainCount+ValidCount;
    SetLength(X,Total*Steps);SetLength(Y,Total);
    SetLength(TestX,TestCount*Steps);SetLength(TestY,TestCount);
    for J:=0 to TrainCount-1 do BuildWindow(J,J,X,Y);
    for J:=0 to ValidCount-1 do begin
      K:=J+TrainCount;BuildWindow(J+A,K,X,Y);
      ValidReference:=ValidReference+Sqr(Y[K])/ValidCount;
    end;
    for J:=0 to TestCount-1 do BuildWindow(J+B,J,TestX,TestY);
  finally
    Dates.Free;Fields.Free;Lines.Free;
  end;
end;
function TWindows.BeginFit(S:Int64;Device:Integer;Evolve:Boolean;Epochs,Patience:Integer;Target:Double):Int64;
begin
  if Evolve then
    Result:=RNN_StartEvolution(S,@X[0],Length(X),@Y[0],Length(Y),TrainCount,ValidCount,Device,
      64,0.002,Epochs,Patience,Target,2015,4,3,2,0.12,1)
  else
    Result:=RNN_StartFit(S,@X[0],Length(X),@Y[0],Length(Y),TrainCount,ValidCount,Device,
      64,0.002,Epochs,Patience,Target,2015);
  if Result<=0 then raise Exception.Create(RNNError);
end;
function OpenGraph(const Graph:UTF8String):Int64;
var V:Int64;
begin
  if RNN_GetAbiVersion<>10000 then raise Exception.Create('RemindNN 1.0 required');
  Result:=RNN_OpenSession(Steps,1,1,32);
  if Result<=0 then raise Exception.Create(RNNError);
  try
    V:=RNN_StageGraph(Result,PByte(PAnsiChar(Graph)),Length(Graph),2015);
    if (V<=0) or (RNN_Activate(Result,V)<>0) then raise Exception.Create(RNNError);
  except
    RNN_Close(Result);raise;
  end;
end;
procedure SaveVersion(S,V:Int64;const Path:string);
var Data:TRNNBytes; F:TFileStream;
begin
  Data:=RNNCheckpoint(S,V);
  if FileExists(Path) then raise Exception.Create('Choose a new file name');
  F:=TFileStream.Create(Path,fmCreate);
  try F.WriteBuffer(Data[0],Length(Data));finally F.Free;end;
end;
end.
