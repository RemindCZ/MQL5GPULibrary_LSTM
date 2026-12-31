#include "internal.h"
#include <thread>

namespace remind {
void validate(const Shape& s,const Options& o) {
    check(o.train>0 && o.valid>0 && o.train<=10000000 && o.valid<=10000000,
          "Both training and validation rows are required");
    check(int64_t(o.train+o.valid)*(s.stride()+s.outputs)<=134217728,"Data exceed 1 GiB per fit");
    check(o.backend==RNN_CPU || o.backend==RNN_CUDA,"Unknown training backend");
    check(o.batch>0 && o.batch<=4096 && o.rate>=1e-8 && o.rate<=1,"Invalid batch or learning rate");
    check(o.epochs>=0 && o.patience>=0 && std::isfinite(o.target) && o.target>=0 &&
          (o.epochs || o.patience || o.target>0),"Specify an epoch budget, patience or a positive target");
    check(o.population>=1 && o.population<=64 && o.generations>=1 && o.generations<=1000000 &&
          o.workers>=1 && o.workers<=std::min(16,o.population) && o.mutation>=0 && o.mutation<=1 &&
          (o.topology==0 || o.topology==1),"Invalid evolution settings");
}
namespace {
using RNG=std::mt19937;
struct Candidate {
    std::shared_ptr<const Net> net;
    double rate;
    unsigned seed;
    int parent=0,mate=0,changed=0;
};
double score(Engine& engine,const Net& net,const Options& opt,const Data& data,Progress& p) {
    const int stride=net.input*net.sequence,outputs=net.output;
    const int batch=std::min(opt.batch,opt.valid);
    Values y(size_t(batch)*outputs);
    double loss=0;
    for(int row=0;row<opt.valid;row+=batch) {
        if(p.cancel.load())return std::numeric_limits<double>::infinity();
        const int n=std::min(batch,opt.valid-row);
        engine.predict(data.x.data()+size_t(row+opt.train)*stride,n,y.data());
        const double* labels=data.y.data()+size_t(row+opt.train)*outputs;
        for(int i=0;i<n*outputs;++i) {
            double e=y[i]-labels[i];
            loss+=e*e;
        }
    }
    if(!std::isfinite(loss))throw std::runtime_error("Validation diverged");
    return loss/(double(opt.valid)*outputs);
}
void record(Progress& p,const Candidate& c,int generation,int member,int epoch,double value,double lr,int count) {
    std::lock_guard<std::mutex> lock(p.mutex);
    auto& m=p.metrics;
    m[0]=generation;m[1]=member;m[2]=epoch;m[3]=value;m[5]=lr;
    if(m[4]<0 || value<m[4]) {m[4]=value;m[10]=generation;m[11]=member;m[12]=epoch;}
    p.history.push_back({double(generation),double(member),double(epoch),value,m[4],lr,
                         double(count),double(c.parent),double(c.mate),double(c.changed)});
    if(p.history.size()>65536)p.history.pop_front();
    ++m[9];
}
Result fit(const Candidate& c,int gen,int id,const Options& opt,const Data& data,Progress& p) {
    const Net& n=*c.net;
    auto engine=(opt.backend==RNN_CUDA ? from_cuda:graphfit::from_cpu)(
        n,opt.batch,c.seed,data.x.data(),data.y.data(),opt.train);
    const int count=parameters(n);
    Result res;
    res.gen=gen;res.id=id;res.rate=c.rate;
    // Include epoch zero. A worse retraining must never evict a better parent.
    // Nejdřív si změřím, co síť umí před školením. Už jsem párkrát zažil, že pak uměla míň.
    res.loss=score(*engine,n,opt,data,p);
    if(p.cancel.load())return {};
    record(p,c,gen,id,0,res.loss,c.rate,count);
    double rate=c.rate,anchor=res.loss;
    int stagnant=0,wait=0;
    const int interval=opt.patience ? std::max(1,opt.patience/3):5;
    for(int e=0;!p.cancel.load();) {
        if(opt.target>0 && res.loss<=opt.target){res.reason=RNN_TARGET;break;}
        if(opt.patience && stagnant>=opt.patience){res.reason=RNN_PLATEAU;break;}
        if((opt.epochs && e>=opt.epochs) || e==INT_MAX){res.reason=RNN_BUDGET;break;}
        ++e;
        engine->train_epoch(rate,p.cancel);
        if(p.cancel.load())return {};
        const double value=score(*engine,n,opt,data,p);
        if(p.cancel.load())return {};
        if(value<res.loss) {
            engine->save_best();
            res.loss=value;res.epoch=e;res.rate=rate;
        }
        record(p,c,gen,id,e,value,rate,count);
        // Keep every real minimum, but ignore round-off when counting patience.
        // Minimum si schovám. Kvůli šumu na posledním místě ale grafice další noční nezaplatím.
        if(value < anchor-std::max(1e-14,anchor*1e-5)) {
            anchor=value;stagnant=wait=0;
        } else {
            ++stagnant;
            if(++wait>=interval) {rate=std::max(1e-8,rate*.5);wait=0;}
        }
    }
    if(p.cancel.load())return {};
    if(res.epoch) {
        engine->restore_best();
        auto state=std::make_shared<Net>(engine->weights());
        for(int l=0;l<=int(state->layers.size());++l) {
            for(int f=0;f<(l==int(state->layers.size())?2:6);++f)
                for(float x:tensor(*state,l,f))if(!std::isfinite(x))throw std::runtime_error("Non-finite model");
        }
        res.net=std::move(state);
    } else res.net=c.net;
    return res;
}
bool compatible(const dn::LayerState& a,const dn::LayerState& b) {
    return a.type==b.type && a.input==b.input && a.hidden==b.hidden &&
           a.node.parents==b.node.parents && a.node.merge==b.node.merge &&
           a.node.activation==b.node.activation;
}
// Resize only when all downstream shapes remain valid. Preserve complete
// homologous layers. Never splice a recurrent gate into a different layout.
bool resize(Net& n,RNG& rng,int batch) {
    Config cfg=describe(n);
    const Shape shape{n.sequence,n.input,n.output};
    size_t start=rng()%cfg.layers.size();
    for(size_t j=0;j<cfg.layers.size();++j) {
        auto changed=cfg;
        auto& l=changed.layers[(start+j)%cfg.layers.size()];
        if(l.type==4)continue;
        int delta=std::max(1,l.width/8);
        l.width+=l.width>delta && rng()%2 ? -delta:delta;
        changed.seed=rng();
        try {validate(shape,changed,batch);}
        catch(const std::invalid_argument&) {continue;}
        catch(const std::runtime_error&) {continue;} // e.g. unequal branches in a sum
        Net child=graphfit::initialize(changed,n.sequence,n.input,n.output);
        for(size_t i=0;i<n.layers.size();++i)
            if(compatible(n.layers[i],child.layers[i]))child.layers[i]=n.layers[i];
        if(n.output_input==child.output_input)child.weights=n.weights;
        child.bias=n.bias;
        n=std::move(child);
        return true;
    }
    return false;
}
Candidate child(const std::vector<Result>& pool,int index,const Options& o,RNG& rng) {
    const int elite=std::min(int(pool.size()),std::max(2,o.population/4));
    const auto& a=pool[index==0 ? 0:rng()%elite];
    Candidate c{a.net,a.rate,rng(),a.id};
    if(index==0)return c;
    auto n=std::make_shared<Net>(*a.net);
    if(elite>1) {
        const auto& b=pool[(&a-&pool[0]+1+rng()%(elite-1))%elite];
        for(size_t i=0;i<n->layers.size();++i) {
            auto& dst=n->layers[i];
            const auto& src=b.net->layers[i];
            // Křížit vrstvy jen podle počtu vah je jako vybírat náhradní díly podle váhy.
            if(compatible(dst,src) && rng()%2) {dst=src;c.mate=b.id;}
        }
    }
    std::bernoulli_distribution mutate(o.mutation);
    if(o.topology && mutate(rng))c.changed=resize(*n,rng,o.backend?o.batch:1);
    std::normal_distribution<float> noise(0,.045f);
    auto perturb=[&](graphfit::Floats& v) {
        for(auto& value:v)if(mutate(rng))value+=noise(rng);
    };
    for(auto& l:n->layers) {
        perturb(l.weights);perturb(l.bias);perturb(l.candidate_x);
        perturb(l.candidate_h);perturb(l.bias_x);perturb(l.bias_h);
    }
    perturb(n->weights);perturb(n->bias);
    c.net=std::move(n);
    c.rate=std::clamp(a.rate*std::exp(std::uniform_real_distribution<double>(-.35,.35)(rng)),1e-8,1.);
    return c;
}
} // namespace

void train(const Net& initial,const Options& o,const Data& d,Progress& p) {
    RNG rng(o.seed);
    std::vector<Result> pool(1);
    pool.front().net=std::make_shared<Net>(initial);
    pool.front().rate=o.rate;
    for(int gen=1;gen<=o.generations && !p.cancel.load();++gen) {
        std::vector<Candidate> members;
        for(int i=0;i<o.population;++i)members.push_back(child(pool,i,o,rng));
        if(o.population==1)members.front().seed=o.seed;
        std::vector<Result> results(o.population);
        std::atomic<int> next{0};
        std::exception_ptr failure;
        auto run=[&] {
            try {
                for(;;) {
                    const int i=next.fetch_add(1);
                    if(i>=o.population || p.cancel.load())break;
                    {
                        std::lock_guard<std::mutex> lock(p.mutex);
                        p.metrics[13]=std::max(p.metrics[13],double(++p.running));
                    }
                    results[i]=fit(members[i],gen,i+1,o,d,p);
                    std::lock_guard<std::mutex> lock(p.mutex);
                    --p.running;
                    if(results[i].net)++p.metrics[6];
                }
            } catch(...) {
                std::lock_guard<std::mutex> lock(p.mutex);
                if(!failure)failure=std::current_exception();
                p.cancel.store(true);
            }
        };
        std::vector<std::thread> group;
        group.reserve(o.workers-1);
        try {
            for(int i=1;i<o.workers;++i)group.emplace_back(run);
            run();
        } catch(...) {
            p.cancel.store(true);
            for(auto& t:group)t.join();
            throw;
        }
        for(auto& t:group)t.join();
        if(failure)std::rethrow_exception(failure);
        if(p.cancel.load())return;
        std::stable_sort(results.begin(),results.end(),[](const Result& a,const Result& b){return a.loss<b.loss;});
        pool=std::move(results);
        std::lock_guard<std::mutex> lock(p.mutex);
        if(pool.front().loss<p.best.loss)p.best=pool.front();
        if(o.target>0 && p.best.loss<=o.target)break;
    }
    std::lock_guard<std::mutex> lock(p.mutex);
    if(p.cancel.load())return;
    if(!p.best.net)throw std::runtime_error("Missing champion");
    p.metrics[8]=p.best.reason==RNN_TARGET?RNN_TARGET:(o.population==1?p.best.reason:RNN_BUDGET);
    p.metrics[4]=p.best.loss;
    p.metrics[10]=p.best.gen;p.metrics[11]=p.best.id;p.metrics[12]=p.best.epoch;
}
} // namespace remind
