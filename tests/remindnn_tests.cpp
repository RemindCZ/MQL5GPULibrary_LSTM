#include "RemindNN.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Id=int64_t;
using Vec=std::vector<double>;
std::string message(Id s=0,Id job=0) {
    uint8_t bytes[1024]{};
    RNN_GetJobError(s,job,bytes,1024);
    return reinterpret_cast<char*>(bytes);
}
#define TEST(condition) do {if(!(condition))throw std::runtime_error(std::string(#condition)+" line "+std::to_string(__LINE__)+" "+message());} while(false)
struct Session {
    Id s;
    Session(int t,int f,int h,int cap=16):s(RNN_OpenSession(t,f,h,cap)){TEST(s>0);}
    ~Session(){RNN_Close(s);}
    operator Id() const {return s;}
};
int wait(Id s,Id j) {
    const auto start=std::chrono::steady_clock::now();
    int status;
    while((status=RNN_Poll(s,j))==RNN_PENDING) {
        TEST(std::chrono::steady_clock::now()-start<std::chrono::seconds(70));
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if(status==RNN_FAILED)throw std::runtime_error("Worker: "+message(s,j));
    return status;
}
Id stage(Id s,const std::string& g,int seed=28) {
    return RNN_StageGraph(s,reinterpret_cast<const uint8_t*>(g.data()),int(g.size()),seed);
}
Id activate(Id s,const std::string& g,int seed=28) {
    Id v=stage(s,g,seed);TEST(v>0);TEST(RNN_Activate(s,v)==0);return v;
}
std::vector<uint8_t> save(Id s,Id v) {
    int length=RNN_Export(s,v,nullptr,0);
    TEST(length>0);
    std::vector<uint8_t> bytes(length,0x33);
    TEST(RNN_Export(s,v,bytes.data(),length-1)==length && bytes[0]==0x33);
    TEST(RNN_Export(s,v,bytes.data(),length)==length);
    return bytes;
}
Vec read(Id s,Id job,Id origin,Id version,int n) {
    TEST(job>0 && wait(s,job)==RNN_OK);
    int needed=0;
    Id stamp=0,id=0;
    Vec value(n);
    TEST(RNN_TryRead(s,job,value.data(),n-1,&needed,&stamp,&id)==RNN_BUFFER);
    TEST(needed==n && stamp==origin && id==version);
    TEST(RNN_TryRead(s,job,value.data(),n,&needed,&stamp,&id)==0);
    TEST(RNN_Release(s,job)==0);
    TEST(RNN_Poll(s,job)==RNN_UNKNOWN);
    return value;
}
const char* graph="LSTM 4 linear 0 concat -1\nGRU 4 linear 0 concat -1\n"
                  "Identity 0 linear 0 sum 0 1\nRNN 4 linear 0 concat 2 -1\n"
                  "Dense 5 tanh 0 concat 3";
void contract() {
    TEST(RNN_GetAbiVersion()==10000);
    TEST(RNN_OpenSession(-1,1,1,2)==RNN_INVALID);
    TEST(RNN_OpenSession(2147483647,2147483647,2,1)==RNN_INVALID);
    Session s(3,2,2,2);
    TEST(stage(s,"RNN 3 tanh 0 concat -1")<0);
    TEST(stage(s,"Dense 4 relu 0 concat -1\nIdentity 0 linear 0 sum 0 -1")<0);
    TEST(stage(s,"GRU 0 linear 0 concat -1")<0);
    TEST(stage(s,"Dense 2 relu 0 concat 9")<0);
    TEST(stage(s,"Dense 4 linear 0 concat -1\nDense 3 tanh 0 concat -1")<0);
    Id old=stage(s,graph),v=stage(s,graph);
    TEST(old>0 && v>old && RNN_Activate(s,old)==RNN_STALE);
    TEST(RNN_Activate(s,v)==0 && RNN_ActiveVersion(s)==v);
    TEST(RNN_ReadTensor(s,v,1,RNN_WX,0,nullptr,0)==8);
    TEST(RNN_ReadTensor(s,v,1,RNN_WH,0,nullptr,0)==16);
    TEST(RNN_ReadTensor(s,v,5,RNN_W,0,nullptr,0)==10);
    double q=0;
    TEST(RNN_ReadTensor(s,v,1,RNN_WX,8,&q,1)<0);
    TEST(RNN_ReadTensor(s,v,1,RNN_WX,7,&q,1)==1 && std::isfinite(q));
    Vec x={.6,-.7,.1,.4,.7,-.9},source=x;
    auto first=RNN_Submit(s,1234567890123LL,x.data(),6);
    auto second=RNN_Submit(s,88,x.data(),6);
    TEST(RNN_Submit(s,4,x.data(),6)==RNN_FULL);
    x[0]=std::numeric_limits<double>::quiet_NaN();
    TEST(RNN_Submit(s,4,x.data(),6)==RNN_INVALID);
    TEST(RNN_Submit(s,4,x.data(),5)==RNN_INVALID);
    auto alt=activate(s,"RNN 2 linear 0 concat -1");
    auto y=read(s,second,88,v,2);
    TEST(read(s,first,1234567890123LL,v,2)==y);
    TEST(RNN_Rollback(s)==v);
    auto bytes=save(s,v);
    TEST(RNN_Stage(s,bytes.data(),int(bytes.size())-5)<0);
    TEST(RNN_ActiveVersion(s)==v);
    Id restored=RNN_Stage(s,bytes.data(),int(bytes.size()));
    TEST(restored>alt && RNN_Activate(s,restored)==0);
    TEST(save(s,restored)==bytes);
    TEST(read(s,RNN_Submit(s,1,source.data(),6),1,restored,2)==y);
    Session mismatch(2,2,2);
    TEST(RNN_Stage(mismatch,bytes.data(),int(bytes.size()))<0);
    const std::string v3="SEQMODEL_V3 SEQ_LEN 1 LAYERS 1 0 1 1 0 2 1 0 1 0 OUTPUT 1 1 1 0";
    Session legacy(1,1,1);
    auto id=RNN_Stage(legacy,reinterpret_cast<const uint8_t*>(v3.data()),int(v3.size()));
    TEST(id>0 && RNN_Activate(legacy,id)==0);
    double input=.32;
    TEST(std::abs(read(legacy,RNN_Submit(legacy,9,&input,1),9,id,1)[0]-std::tanh(input))<1e-6);
    std::cout<<"Contract, five operators, V3/V4, activation, rollback and prediction identity OK\n";
}
void concurrent() {
    std::vector<std::thread> threads;
    for(int k=0;k<8;++k)threads.emplace_back([=]{
        Session s(3,2,2);
        auto v=activate(s,graph,100+k);
        Vec x(6,.01*k+.05);
        auto reference=read(s,RNN_Submit(s,7,x.data(),6),7,v,2);
        for(int batch=0;batch<8;++batch) {
            Id j[8]{};
            for(int i=0;i<8;++i)j[i]=RNN_Submit(s,10000*k+100*batch+i,x.data(),6);
            for(int i=7;i>=0;--i)TEST(read(s,j[i],10000*k+100*batch+i,v,2)==reference);
        }
    });
    for(auto& t:threads)t.join();
    std::cout<<"8 sessions, 512 pending/result/release checks OK\n";
}
void fit(int device) {
    if(device)TEST(RNN_ProbeCuda()==0);
    Session s(3,2,2);
    auto v=activate(s,graph);
    Vec x(6*97),y(2*97);
    for(int i=0;i<97;++i) {
        for(int k=0;k<6;++k)x[6*i+k]=std::sin(.46*i+.19*k);
        y[2*i]=.55*x[6*i+1]-.1;y[2*i+1]=-.7*x[6*i+3]+.05;
    }
    auto launch=[&](int limit,double target=0.) {
        return RNN_StartFit(s,x.data(),int(x.size()),y.data(),int(y.size()),73,24,device,12,
                            .012,limit,7,target,311);
    };
    TEST(RNN_StartFit(s,x.data(),581,y.data(),194,73,24,device,12,.01,8,7,0,1)<0);
    Id j=launch(18);
    TEST(j>0);
    auto live=RNN_Submit(s,1,x.data(),6);
    auto before=read(s,live,1,v,2);
    TEST(wait(s,j)==0 && RNN_ActiveVersion(s)==v);
    double metrics[RNN_METRICS],history[RNN_RECORD*20];
    TEST(RNN_ReadMetrics(s,j,metrics,RNN_METRICS)==0);
    int nr=RNN_History(s,j,0,history,RNN_RECORD*20);
    TEST(nr>=2 && nr==metrics[9] && metrics[4]<history[3]*.5);
    TEST(metrics[6]==1 && metrics[13]==1);
    auto best=RNN_StageBest(s,j);
    TEST(best>0 && RNN_Activate(s,best)==0);
    TEST(RNN_Release(s,j)==0);
    TEST(read(s,RNN_Submit(s,2,x.data(),6),2,best,2)!=before);
    double mse=0;
    for(int i=73;i<97;++i) {
        auto z=read(s,RNN_Submit(s,i,&x[6*i],6),i,best,2);
        for(int k=0;k<2;k++)mse+=std::pow(z[k]-y[2*i+k],2)/48;
    }
    std::cout<<(device?"CUDA":"CPU")<<" initial MSE="<<history[3]<<" best="<<metrics[4]
             <<" published CPU MSE="<<mse<<" best epoch="<<metrics[12]<<"\n";
    TEST(std::abs(mse-metrics[4])<2e-6);
    TEST(RNN_Rollback(s)==v);
    j=launch(0,100);
    TEST(j>0 && wait(s,j)==0 && RNN_ReadMetrics(s,j,metrics,RNN_METRICS)==0);
    TEST(metrics[8]==RNN_TARGET && metrics[12]==0 && RNN_Release(s,j)==0);
    j=RNN_StartEvolution(s,x.data(),582,y.data(),194,73,24,device,12,.012,3,5,0,311,4,2,2,1.0,1);
    TEST(j>0 && wait(s,j)==0);
    TEST(RNN_ReadMetrics(s,j,metrics,RNN_METRICS)==0 && metrics[6]==8 && metrics[13]==2);
    Vec logs(1000);
    nr=RNN_History(s,j,0,logs.data(),int(logs.size()));
    int changes=0;
    for(int i=0;i<nr;++i)if(logs[i*10+2]==0 && logs[i*10+9]==1)++changes;
    TEST(changes>0 && metrics[4]<=logs[3]);
    TEST(RNN_StageBest(s,j)>0 && RNN_ActiveVersion(s)==v && RNN_Release(s,j)==0);
    std::cout<<"Evolution 4 x 2, workers="<<metrics[13]<<", changed shapes="<<changes<<", best="<<metrics[4]<<"\n";
    j=RNN_StartFit(s,x.data(),582,y.data(),194,73,24,device,12,.01,0,0,1e-30,31);
    TEST(j>0);
    TEST(RNN_Cancel(s,j)==RNN_OK && wait(s,j)==RNN_CANCELLED);
    TEST(RNN_StageBest(s,j)==RNN_CANCELLED && RNN_Release(s,j)==0 && RNN_ActiveVersion(s)==v);
    std::cout<<"Target and cancellation OK\n";
}
void plateau() {
    Session s(1,1,1);
    activate(s,"Dense 1 linear 0 concat -1");
    Vec x(32,0),y(32,0);
    auto j=RNN_StartFit(s,x.data(),32,y.data(),32,24,8,RNN_CPU,4,.03,0,6,0,111);
    TEST(j>0 && wait(s,j)==0);
    double metrics[RNN_METRICS],history[80];
    TEST(RNN_ReadMetrics(s,j,metrics,RNN_METRICS)==0 && metrics[8]==RNN_PLATEAU && metrics[12]==0);
    TEST(RNN_History(s,j,0,history,80)==7 && history[65]<history[5]);
    std::cout<<"Adaptive LR, epoch zero and plateau stop OK\n";
}
void xs() {
    std::mt19937 rng(174);
    std::uniform_real_distribution<double> sample(-1,1);
    Vec logits(69),prob(24),grad(69),scratch(69);
    for(int k=0;k<2048;++k) {
        for(auto& z:logits)z=sample(rng)*(k%2?1000:1);
        TEST(RNN_XSDecode(logits.data(),69,prob.data(),24)==0);
        for(int i=0;i<24;++i) {
            TEST(prob[i]>=0 && prob[i]<=1);
            if(i%6)TEST(prob[i]<=prob[i-1]+1e-12);
            if(i>=6)TEST(prob[i]+1e-12>=prob[i-6]);
        }
    }
    const int paths[][4]={{0,0,0,0},{6,6,6,6},{1,1,3,6},{0,4,5,5},{2,3,3,4}};
    double worst=0;
    for(auto& path:paths) {
        for(auto& z:logits)z=sample(rng);
        auto eval=[&](Vec& g) {
            double loss=0;TEST(RNN_XSLoss(logits.data(),69,path,4,g.data(),69,&loss)==0);
            TEST(std::isfinite(loss));return loss;
        };
        eval(grad);
        for(int k=0;k<69;++k) {
            double v=logits[k];logits[k]=v+1e-5;double a=eval(scratch);
            logits[k]=v-1e-5;double b=eval(scratch);logits[k]=v;
            TEST(std::isfinite(grad[k]));
            worst=std::max(worst,std::abs((a-b)/2e-5-grad[k]));
        }
    }
    TEST(worst<1e-8);
    int bad[]={1,4,3,6};
    double loss=0;
    TEST(RNN_XSLoss(logits.data(),69,bad,4,grad.data(),69,&loss)==RNN_INVALID);
    std::cout<<"XS 2048 monotonicity checks, 345 derivatives, worst error="<<worst<<"\n";
}
int main(int argc,char**) try {
    std::cout<<std::unitbuf;
    if(argc>1)fit(RNN_CUDA);
    else {contract();concurrent();fit(RNN_CPU);plateau();xs();}
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
