#include "RemindNN.h"
#include <algorithm>
#include <cmath>

namespace {
// Rows are conditional transitions of the maximum excursion so far.
// State 0..6 counts thresholds reached. No transition can move backwards.
int xs(const double* logits,int n,double* out,const int* path,double* grad,double* loss) noexcept {
    if(!logits || n!=69)return RNN_INVALID;
    for(int i=0;i<n;++i)if(!std::isfinite(logits[i]) || std::abs(logits[i])>1e30)return RNN_INVALID;
    int state[5]={};
    if(path)for(int t=0;t<4;++t) {
        if(path[t]<state[t] || path[t]>6)return RNN_INVALID;
        state[t+1]=path[t];
    }
    double weight[4][7][7]={},pi[5][7]={},err[4][6]={},objective=0;
    int index[4][7]={},at=0;
    pi[0][0]=1;
    // Cena se vrátit může. Že už cestou trefila 20×S, jí z historie nevymažu.
    for(int t=0;t<4;++t) {
        for(int i=0;i<(t==0?1:7);++i) {
            double z[7]={},mx=0,sum=0;
            index[t][i]=at;
            for(int j=i+1;j<7;++j) {
                z[j]=logits[at++];
                mx=std::max(mx,z[j]);
            }
            for(int j=i;j<7;++j)sum+=std::exp(z[j]-mx);
            for(int j=i;j<7;++j) {
                const double logp=z[j]-mx-std::log(sum);
                const double p=std::exp(logp);
                weight[t][i][j]=p;
                pi[t+1][j]+=pi[t][i]*p;
                if(path && i==state[t] && j==state[t+1])objective-=logp/4;
            }
        }
        double tail=0;
        for(int k=6;k>0;--k) {
            tail+=pi[t+1][k];
            if(out)out[6*t+k-1]=std::clamp(tail,0.,1.);
            if(path) {
                const double e=tail-double(state[t+1]>=k);
                err[t][k-1]=e;
                objective+=e*e/24;
            }
        }
    }
    if(!path)return RNN_OK;
    double next[7]={};
    for(int t=3;t>=0;--t) {
        double g[7]={},running=0;
        for(int j=0;j<7;++j) {
            if(j)running+=err[t][j-1]/12;
            g[j]=next[j]+running;
        }
        for(int i=0;i<(t==0?1:7);++i) {
            double mean=0;
            for(int j=i;j<7;++j)mean+=weight[t][i][j]*g[j];
            next[i]=mean;
            int k=index[t][i];
            for(int j=i+1;j<7;++j) {
                const double p=weight[t][i][j];
                grad[k++]=pi[t][i]*p*(g[j]-mean)+(i==state[t]?(p-double(j==state[t+1]))*.25:0.);
            }
        }
    }
    *loss=objective;
    return RNN_OK;
}
} // namespace
extern "C" int RNN_XSDecode(const double* x,int n,double* y,int ny) {
    if(!y || ny<24)return RNN_BUFFER;
    return xs(x,n,y,nullptr,nullptr,nullptr);
}
extern "C" int RNN_XSLoss(const double* x,int n,const int* path,int ns,double* g,int ng,double* loss) {
    if(!path || ns!=4)return RNN_INVALID;
    if(!g || ng<69 || !loss)return RNN_BUFFER;
    return xs(x,n,nullptr,path,g,loss);
}
