program RemindNNPanel;
{$mode objfpc}{$H+}{$codepage utf8}
uses Interfaces, Forms, Classes, SysUtils, Graphics, Controls, Dialogs, ExtCtrls,
     StdCtrls, Math, IniFiles, RemindNN, MarketRows;

const
  Night = $0020170E; Surface = $00312416; Ink = $00FFF5EA;
  Muted = $00C5AA92; Grid = $00433625;
  Cyan = $00F1CF45; Mint = $00B7D94C; Amber = $006EB9FF;
type
  TMain = class(TForm)
  public
    Book:TMemIniFile;
    Data:TWindows;
    SourceName,MessageText:string;
    S,J,V:Int64;
    Stats:TRNNMetrics;
    Graph:TMemo;
    SourceButton,StartButton,StopButton,SaveButton:TButton;
    Device,Mode:TComboBox;
    Sheet:TPaintBox;
    Tick:TTimer;
    Samples:TRNNData;
    Running:Boolean;
    Seen:Integer;
    function L(const Key:string):string;
    procedure Draw(Sender:TObject);
    procedure Arrange(Sender:TObject);
    procedure OpenFile(Sender:TObject);
    procedure SetSource(const Path:string);
    procedure StartFit(Sender:TObject);
    procedure CancelFit(Sender:TObject);
    procedure SaveFile(Sender:TObject);
    procedure RefreshJobs(Sender:TObject);
    procedure Buttons;
    procedure AutoStart(Arg:PtrInt);
    constructor Create(AOwner:TComponent);override;
    destructor Destroy;override;
  end;

function TMain.L(const Key:string):string;
begin
  Result:=Book.ReadString('Panel',Key,Key);
end;
constructor TMain.Create(AOwner:TComponent);
  function Button(const Key:string; Handler:TNotifyEvent):TButton;
  begin
    Result:=TButton.Create(Self);Result.Parent:=Self;
    Result.Caption:=L(Key);Result.OnClick:=Handler;Result.Font.Color:=clWindowText;
  end;
  function Selector(const A,B:string):TComboBox;
  begin
    Result:=TComboBox.Create(Self);Result.Parent:=Self;
    Result.Style:=csDropDownList;Result.Items.Add(A);Result.Items.Add(B);
    Result.ItemIndex:=0;Result.Font.Color:=clWindowText;
  end;
var Lang,Path:string;
begin
  inherited CreateNew(AOwner,1);
  Lang:='cs';
  if FindCmdLineSwitch('en') then Lang:='en';
  Path:=ExtractFilePath(ParamStr(0))+'RemindNN.'+Lang+'.ini';
  if not FileExists(Path) then raise Exception.CreateFmt('Missing %s',[Path]);
  Book:=TMemIniFile.Create(Path);
  Caption:='RemindNN    /    REMIND.CZ';Color:=Night;
  Font.Name:='Segoe UI';Font.Size:=10;Font.Color:=Ink;
  DoubleBuffered:=True;Position:=poScreenCenter;
  Constraints.MinWidth:=1040;Constraints.MinHeight:=680;
  ClientWidth:=1260;ClientHeight:=760;
  Sheet:=TPaintBox.Create(Self);Sheet.Parent:=Self;Sheet.Align:=alClient;
  SourceButton:=Button('open',@OpenFile);
  StartButton:=Button('start',@StartFit);
  StopButton:=Button('stop',@CancelFit);
  SaveButton:=Button('save',@SaveFile);
  Device:=Selector('CPU','CUDA');
  Mode:=Selector(L('fit'),L('evolve'));
  Graph:=TMemo.Create(Self);Graph.Parent:=Self;
  Graph.Font.Name:='Consolas';Graph.Font.Size:=10;
  Graph.Font.Color:=Ink;Graph.Color:=Night;Graph.ScrollBars:=ssAutoBoth;
  Graph.WordWrap:=False;Graph.Text:=DefaultNetwork;
  Tick:=TTimer.Create(Self);Tick.Enabled:=False;Tick.Interval:=160;Tick.OnTimer:=@RefreshJobs;
  Stats[4]:=-1; MessageText:=L('empty');
  Sheet.OnPaint:=@Draw;OnResize:=@Arrange;
  Arrange(nil);Buttons;
  if FindCmdLineSwitch('max') then WindowState:=wsMaximized;
  if ParamCount>0 then Application.QueueAsyncCall(@AutoStart,0);
end;
destructor TMain.Destroy;
begin
  if Assigned(Tick) then Tick.Enabled:=False;
  if S>0 then RNN_Close(S);
  Data.Free;Book.Free;
  inherited Destroy;
end;
procedure TMain.AutoStart(Arg:PtrInt);
begin
  if (ParamCount>0) and FileExists(ParamStr(1)) then begin
    SetSource(ParamStr(1));
    if FindCmdLineSwitch('cuda') then Device.ItemIndex:=1;
    if FindCmdLineSwitch('evolve') then Mode.ItemIndex:=1;
    if FindCmdLineSwitch('run') then StartFit(nil);
  end;
end;
procedure TMain.Arrange(Sender:TObject);
var W,H:Integer;
begin
  W:=ClientWidth;H:=ClientHeight;
  SourceButton.SetBounds(38,142,300,38);
  Device.SetBounds(38,248,99,36);Mode.SetBounds(150,248,188,36);
  Graph.SetBounds(38,331,300,H-523);
  StartButton.SetBounds(38,H-158,196,42);StopButton.SetBounds(244,H-158,94,42);
  SaveButton.SetBounds(38,H-106,300,39);
  Sheet.Invalidate;
end;
procedure TMain.Buttons;
begin
  SourceButton.Enabled:=not Running;
  Device.Enabled:=not Running;Mode.Enabled:=not Running;
  Graph.ReadOnly:=Running;StartButton.Enabled:=Assigned(Data) and not Running;
  StopButton.Enabled:=Running;SaveButton.Enabled:=(V>0) and not Running;
  Sheet.Invalidate;
end;
procedure TMain.SetSource(const Path:string);
var NewData:TWindows;
begin
  NewData:=TWindows.Create(Path);
  if S>0 then RNN_Close(S);
  S:=0;V:=0;J:=0;Data.Free;Data:=NewData;
  SourceName:=ExtractFileName(Path);
  FillChar(Stats,SizeOf(Stats),0);Stats[4]:=-1;
  MessageText:=L('ready');SetLength(Samples,0);Buttons;
end;
procedure TMain.OpenFile(Sender:TObject);
var D:TOpenDialog;
begin
  D:=TOpenDialog.Create(Self);
  try
    D.Filter:='MetaTrader 5 |*.csv;*.tsv;*.txt';
    if D.Execute then SetSource(D.FileName);
  finally D.Free;end;
end;
procedure TMain.StartFit(Sender:TObject);
var NewSession,NewJob:Int64;
begin
  if Running or not Assigned(Data) then Exit;
  NewSession:=OpenGraph(Graph.Text);
  try
    NewJob:=Data.BeginFit(NewSession,Device.ItemIndex,Mode.ItemIndex=1,0,8,0);
  except
    RNN_Close(NewSession);raise;
  end;
  if S>0 then RNN_Close(S);
  S:=NewSession;J:=NewJob;V:=0;Seen:=0;
  SetLength(Samples,0);FillChar(Stats,SizeOf(Stats),0);Stats[4]:=-1;
  MessageText:=L('learning');Running:=True;Tick.Enabled:=True;Buttons;
end;
procedure TMain.CancelFit(Sender:TObject);
begin
  if Running then begin
    RNN_Cancel(S,J);StopButton.Enabled:=False;MessageText:=L('stopping');
  end;
end;
procedure TMain.SaveFile(Sender:TObject);
var D:TSaveDialog;
begin
  D:=TSaveDialog.Create(Self);
  try
    D.Filter:='RemindNN |*.v4';D.DefaultExt:='v4';
    D.FileName:=ChangeFileExt(SourceName,'.v4');
    if D.Execute then begin
      SaveVersion(S,V,D.FileName);MessageText:=L('saved')+'  '+ExtractFileName(D.FileName);
      Sheet.Invalidate;
    end;
  finally D.Free;end;
end;
procedure TMain.RefreshJobs(Sender:TObject);
var Rc,I,N,P:Integer; Rows:array[0..RNN_RECORD*128-1] of Double;
begin
  Rc:=RNN_Poll(S,J);
  if RNN_ReadMetrics(S,J,@Stats[0],Length(Stats))=0 then begin
    repeat
      N:=RNN_History(S,J,Seen,@Rows[0],Length(Rows));
      if N<=0 then Break;
      P:=Length(Samples);SetLength(Samples,P+2*N);
      for I:=0 to N-1 do begin
        Samples[P+I*2]:=Rows[I*RNN_RECORD+3];Samples[P+I*2+1]:=Rows[I*RNN_RECORD+4];
      end;
      Seen:=Seen+N;
    until N<128;
  end;
  if Rc<>RNN_PENDING then begin
    Tick.Enabled:=False;Running:=False;
    if Rc=RNN_OK then begin
      V:=RNN_StageBest(S,J);
      if V>0 then begin
        Graph.Text:=RNNGraph(S,V);
        if Stats[4]<Data.ValidReference then MessageText:=L('complete')
        else MessageText:=L('worse');
      end else MessageText:=RNNError;
    end else if Rc=RNN_CANCELLED then MessageText:=L('cancelled')
    else MessageText:=RNNError(S,J);
    RNN_Release(S,J);J:=0;Buttons;
  end;
  Sheet.Invalidate;
end;
procedure TMain.Draw(Sender:TObject);
var C:TCanvas; W,H,X1,Y1,X2,Y2,DX,I,K,Count,Col:Integer;
    LowV,HighV,Span:Double; Title,Note:string;
  procedure RectFill(X,Y,R,B:Integer;Color:TColor);
  begin
    C.Brush.Style:=bsSolid;C.Brush.Color:=Color;C.FillRect(Rect(X,Y,R,B));C.Brush.Style:=bsClear;
  end;
  procedure LabelAt(X,Y,Size:Integer;Color:TColor;const Value:string;Bold:Boolean=False;MaxWidth:Integer=0);
  var Text:string;
  begin
    C.Font.Name:='Segoe UI';C.Font.Height:=-Size;C.Font.Color:=Color;
    if Bold then C.Font.Style:=[fsBold] else C.Font.Style:=[];
    Text:=Value;
    if (MaxWidth>0) and (C.TextWidth(Text)>MaxWidth) then begin
      while (Length(Text)>1) and (C.TextWidth(Text+'...')>MaxWidth) do Delete(Text,Length(Text),1);
      Text:=Text+'...';
    end;
    C.TextOut(X,Y,Text);
  end;
  procedure Line(X,Y,R,B:Integer;Color:TColor;Width:Integer=1);
  begin C.Pen.Color:=Color;C.Pen.Width:=Width;C.Line(X,Y,R,B);end;
  procedure Card(Idx:Integer;const Key:string;Val:Double;Accent:TColor);
  var X:Integer; Str:string;
  begin
    X:=390+Idx*DX;
    LabelAt(X,100,14,Muted,L(Key),True,DX-8);
    if Val<0 then Str:='—' else Str:=FormatFloat('0.000000',Val);
    LabelAt(X,122,26,Accent,Str,True,DX-6);
  end;
  function GX(A:Integer):Integer;
  begin Result:=X1+Round(A*(X2-X1)/Max(1,Count-1));end;
  function GY(V0:Double):Integer;
  begin Result:=Y2-Round((V0-LowV)*(Y2-Y1)/(HighV-LowV));end;
begin
  C:=Sheet.Canvas;W:=Sheet.Width;H:=Sheet.Height;
  RectFill(0,0,W,H,Night);RectFill(0,0,W,60,Surface);
  RectFill(22,18,26,42,Cyan);
  LabelAt(40,11,26,Ink,'RemindNN',True);LabelAt(188,17,17,Cyan,'1.0   /   REMIND.CZ',True);
  LabelAt(W-285,19,14,Muted,L('profile'),True,270);
  RectFill(20,80,356,H-50,Surface);RectFill(372,80,W-20,H-50,Surface);
  LabelAt(38,99,19,Ink,L('inputs'),True);
  LabelAt(38,187,14,Mint,SourceName,False,300);
  LabelAt(38,222,14,Muted,L('engine'),True);
  LabelAt(38,301,14,Muted,L('topology'),True,300);
  LabelAt(38,H-185,13,Muted,L('patience'),False,300);
  DX:=(W-410) div 3;
  if Stats[4]<0 then Card(0,'last',-1,Cyan) else Card(0,'last',Stats[3],Cyan);
  Card(1,'best',Stats[4],Mint);
  if Assigned(Data) then Card(2,'reference',Data.ValidReference,Ink)
  else Card(2,'reference',-1,Ink);
  Line(390,168,W-40,168,Grid);
  LabelAt(390,185,18,Ink,L('validation'),True);
  Line(W-310,198,W-286,198,Cyan,2);LabelAt(W-280,188,14,Muted,L('curve'));
  Line(W-155,198,W-131,198,Mint,2);LabelAt(W-124,188,14,Muted,L('minimum'));
  X1:=490;Y1:=240;X2:=W-54;Y2:=H-210;
  Count:=Length(Samples) div 2;
  for I:=0 to 4 do Line(X1,Y1+(Y2-Y1)*I div 4,X2,Y1+(Y2-Y1)*I div 4,Grid);
  for I:=0 to 6 do Line(X1+(X2-X1)*I div 6,Y1,X1+(X2-X1)*I div 6,Y2,Grid);
  if Count>0 then begin
    LowV:=Samples[0];HighV:=LowV;
    for I:=0 to Length(Samples)-1 do begin LowV:=Min(LowV,Samples[I]); HighV:=Max(HighV,Samples[I]);end;
    Span:=Max(HighV-LowV,0.000001);LowV:=LowV-0.09*Span;HighV:=HighV+0.09*Span;
    for I:=0 to 4 do LabelAt(390,Y1+(Y2-Y1)*I div 4-9,13,Muted,
      FormatFloat('0.000000',HighV-(HighV-LowV)*I/4),False,96);
    for K:=0 to 1 do begin
      if K=0 then Col:=Cyan else Col:=Mint;
      for I:=1 to Count-1 do
        Line(GX(I-1),GY(Samples[(I-1)*2+K]),GX(I),GY(Samples[I*2+K]),Col,2);
      I:=Count-1;
      RectFill(GX(I)-3,GY(Samples[I*2+K])-3,GX(I)+4,GY(Samples[I*2+K])+4,Col);
    end;
    LabelAt(X1,Y2+8,13,Muted,L('measurements')+'   1 — '+IntToStr(Count));
  end else LabelAt(X1+12,(Y1+Y2) div 2-23,16,Ink,L('hint'),False,X2-X1-20);
  Line(390,H-165,W-40,H-165,Grid);
  Title:=Format(L('progress'),[Round(Stats[0]),Round(Stats[1]),Round(Stats[2])]);
  LabelAt(390,H-151,17,Ink,Title,True,W-630);
  LabelAt(W-225,H-151,16,Cyan,'LR   '+FormatFloat('0.00000000',Stats[5]),True);
  Note:=L('split');
  if Assigned(Data) then Note:=Format(L('rows'),[Data.TrainCount,Data.ValidCount,Length(Data.TestY)]);
  LabelAt(390,H-116,14,Muted,Note,False,W-440);
  if V>0 then LabelAt(390,H-89,14,Mint,Format(L('winner'),[Round(Stats[10]),Round(Stats[11]),Round(Stats[12])]),True);
  LabelAt(22,H-37,15,Amber,MessageText,True,W-44);
end;
var Panel:TMain;
begin
  Application.Scaled:=False;
  Application.MainFormOnTaskBar:=True;
  Application.Title:='RemindNN';
  Application.Initialize;
  Application.CreateForm(TMain,Panel);
  Application.Run;
end.
