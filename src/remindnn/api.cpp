#include "internal.h"
#include <windows.h>
#include <cstring>
#include <cstdio>
#include <map>

namespace remind {
namespace {
thread_local char last_error[640]{};
struct Job {
    Id id=0,origin=0,version=0;
    bool fit=false;
    Options options{};
    Data data;
    Progress progress;
    std::atomic<int> status{RNN_PENDING};
    Values output;
    char error[640]{};
};
using JobPtr=std::shared_ptr<Job>;
struct Revision {Id id=0; ModelPtr model;};
struct Session {
    Shape shape;
    int capacity;
    Revision active,previous,staged;
    std::map<Id,JobPtr> jobs;
};
std::mutex registry;
std::map<Id,Session> sessions;
std::atomic<Id> sequence{1};
std::atomic<int> training_slots{0};
using Lock=std::lock_guard<std::mutex>;
int fail(int code,const char* text) noexcept {
    std::snprintf(last_error,sizeof(last_error),"%s",text);
    return code;
}
template<class F> auto guard(F f) noexcept -> decltype(f()) {
    try {return f();}
    catch(const std::invalid_argument& e){return fail(RNN_INVALID,e.what());}
    catch(const std::out_of_range& e){return fail(RNN_INVALID,e.what());}
    catch(const std::exception& e){return fail(RNN_FAILED,e.what());}
    catch(...){return fail(RNN_FAILED,"Native exception");}
}
Session& session(Id id) {
    auto s=sessions.find(id);
    check(s!=sessions.end(),"Unknown or closed session");
    return s->second;
}
Shape shape_of(Id id) {
    Lock lock(registry);
    return session(id).shape;
}
JobPtr lookup(Id id,Id job) {
    Lock lock(registry);
    auto& jobs=session(id).jobs;
    auto it=jobs.find(job);
    if(it==jobs.end())return {};
    return it->second;
}
ModelPtr revision(Id id,Id version) {
    Lock lock(registry);
    auto& s=session(id);
    for(const auto* v:{&s.active,&s.previous,&s.staged})if(v->id==version && v->model)return v->model;
    throw std::invalid_argument("Unknown or retired model revision");
}
Id stage(Id id,Net n) {
    auto ptr=std::make_shared<Model>(std::move(n));
    Revision old;
    Lock lock(registry);
    auto& s=session(id);
    std::swap(old,s.staged);
    s.staged={sequence.fetch_add(1),std::move(ptr)};
    return s.staged.id;
}
std::string bytes(const uint8_t* p,int count,int maximum) {
    check(p && count>0 && count<=maximum && !std::memchr(p,0,count),"Invalid text buffer or length");
    return {reinterpret_cast<const char*>(p),size_t(count)};
}
int copy(const std::string& value,uint8_t* out,int capacity,bool nul) {
    check(capacity>=0 && (!capacity || out),"Invalid output buffer");
    const int size=int(value.size())+int(nul);
    if(capacity>=size && size)std::memcpy(out,value.c_str(),size);
    return size;
}
void finite(const double* x,int n) {
    check(x && n>0,"Missing data");
    for(int i=0;i<n;++i)check(dn::finite_float(x[i]),"Invalid data: non-finite or outside FP32");
}
struct Task {
    JobPtr job;
    ModelPtr model;
    HMODULE reference=nullptr;
};
void CALLBACK execute(PTP_CALLBACK_INSTANCE instance,void* context) noexcept {
    std::unique_ptr<Task> task(static_cast<Task*>(context));
    // Keep our code resident even if an indicator is removed before completion.
    // Zavřel jsem graf, vlákno si toho ovšem nevšimlo. Nechám mu DLL, dokud z ní nevyleze.
    FreeLibraryWhenCallbackReturns(instance,task->reference);
    auto& j=*task->job;
    int code=RNN_OK;
    try {
        if(j.fit) {
            CallbackMayRunLong(instance);
            train(task->model->state,j.options,j.data,j.progress);
        } else if(!j.progress.cancel.load()) {
            j.output=task->model->predict(j.data.x);
        }
    } catch(const std::exception& ex) {
        std::snprintf(j.error,sizeof(j.error),"%s",ex.what());
        code=RNN_FAILED;
    } catch(...) {
        std::snprintf(j.error,sizeof(j.error),"Native task failed");
        code=RNN_FAILED;
    }
    j.data=Data{};
    task->model.reset();
    if(j.fit)training_slots.fetch_sub(j.options.workers);
    Lock lock(j.progress.mutex);
    if(code==RNN_FAILED)j.progress.metrics[8]=RNN_ERROR;
    else if(j.progress.cancel.load()) {
        code=RNN_CANCELLED;
        j.progress.metrics[8]=RNN_STOP;
        j.progress.best={};
    }
    j.status.store(code);
}
Id submit(Id id,const Revision& rev,JobPtr j) {
    auto task=std::make_unique<Task>();
    task->job=j;task->model=rev.model;
    Lock lock(registry);
    auto& s=session(id);
    if(s.active.id!=rev.id)return fail(RNN_STALE,"Model changed during submission");
    if(int(s.jobs.size())>=s.capacity)return fail(RNN_FULL,"Release completed jobs to free capacity");
    if(j->fit) {
        for(const auto& item:s.jobs)
            if(item.second->fit && item.second->status.load()==RNN_PENDING)
                return fail(RNN_BUSY,"Session already has a running fit");
        if(training_slots.load()+j->options.workers>16)return fail(RNN_BUSY,"Training worker limit reached");
    }
    j->id=sequence.fetch_add(1);
    j->version=rev.id;
    s.jobs.emplace(j->id,j);
    if(j->fit)training_slots.fetch_add(j->options.workers);
    if(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,reinterpret_cast<LPCWSTR>(&execute),&task->reference)) {
        // Transfer ownership before the callback can start, including fast CPU completions.
        Task* raw=task.release();
        if(TrySubmitThreadpoolCallback(execute,raw,nullptr))return j->id;
        task.reset(raw);
        FreeLibrary(task->reference);
    }
    if(j->fit)training_slots.fetch_sub(j->options.workers);
    s.jobs.erase(j->id);
    return fail(RNN_FAILED,"Could not queue Windows worker");
}
Revision active(Id id) {
    Lock lock(registry);
    auto& s=session(id);
    check(s.active.model!=nullptr,"Activate a staged model first");
    return s.active;
}
Id start(Id id,const double* x,int nx,const double* y,int ny,const Options& opt) {
    auto rev=active(id);
    auto shape=shape_of(id);
    validate(shape,opt);
    const auto& net=rev.model->state;
    validate(shape,describe(net),opt.backend ? opt.batch:1);
    check(int64_t(parameters(net))*(2LL*opt.population+6LL*opt.workers)<=536870912,
          "Evolution weight budget exceeded");
    const int rows=opt.train+opt.valid;
    check(nx==rows*shape.stride() && ny==rows*shape.outputs,"Input or label count mismatch");
    finite(x,nx);finite(y,ny);
    auto j=std::make_shared<Job>();
    j->fit=true;
    j->options=opt;
    j->progress.metrics[3]=j->progress.metrics[4]=-1;
    j->progress.metrics[7]=opt.population*opt.generations;
    j->data.x.assign(x,x+nx);j->data.y.assign(y,y+ny);
    return submit(id,rev,std::move(j));
}
} // namespace
} // namespace remind
using namespace remind;
extern "C" {
int RNN_GetAbiVersion() {return 10000;}
int RNN_GetCapabilities() {
    return guard([]()->int {return RNN_INFERENCE|RNN_TRAIN|RNN_GENETICS|RNN_GRAPH|RNN_XS|RNN_ASYNC|
        (has_cuda()?RNN_CUDA_MODULE:0);});
}
int RNN_ProbeCuda(){return guard([]()->int {probe_cuda();return RNN_OK;});}
Id RNN_OpenSession(int steps,int features,int outputs,int capacity) {
    return guard([&]()->Id {
        check(dn::product(steps,features) && steps*features<=4194304 && outputs>0 && outputs<=65536 &&
              capacity>=1 && capacity<=64,"Invalid session shape or capacity");
        Lock lock(registry);
        if(sessions.size()>=64)return fail(RNN_FULL,"Session limit reached");
        Id id=sequence.fetch_add(1);
        sessions.emplace(id,Session{{steps,features,outputs},capacity,{},{},{},{}});
        return id;
    });
}
int RNN_Close(Id id) {
    return guard([&]()->int {
        Session removed{};
        Lock lock(registry);
        auto it=sessions.find(id);
        if(it==sessions.end())return RNN_UNKNOWN;
        for(auto& item:it->second.jobs)item.second->progress.cancel.store(true);
        removed=std::move(it->second);
        sessions.erase(it);
        return RNN_OK;
    });
}
Id RNN_StageGraph(Id s,const uint8_t* text,int length,int seed) {
    return guard([&]()->Id {
        try {return stage(s,make(shape_of(s),bytes(text,length,1048576),unsigned(seed)));}
        catch(const std::runtime_error& e){return fail(RNN_INVALID,e.what());}
    });
}
Id RNN_Stage(Id s,const uint8_t* data,int length) {
    return guard([&]()->Id {
        try {return stage(s,decode(shape_of(s),bytes(data,length,335544320)));}
        catch(const std::runtime_error& e){return fail(RNN_INVALID,e.what());}
    });
}
Id RNN_StageBest(Id s,Id job) {
    return guard([&]()->Id {
        auto j=lookup(s,job);
        if(!j)return RNN_UNKNOWN;
        if(!j->fit)return RNN_INVALID;
        int code=j->status.load();
        if(code!=RNN_OK)return code==RNN_PENDING?RNN_BUSY:code;
        return stage(s,*j->progress.best.net);
    });
}
int RNN_Activate(Id id,Id version) {
    return guard([&]()->int {
        Revision old;
        Lock lock(registry);
        auto& s=session(id);
        if(!version || s.staged.id!=version)return fail(RNN_STALE,"Staged revision changed");
        old=std::move(s.previous);
        s.previous=std::move(s.active);s.active=std::move(s.staged);s.staged={};
        return RNN_OK;
    });
}
Id RNN_Rollback(Id id) {
    return guard([&]()->Id {
        Lock lock(registry);
        auto& s=session(id);
        if(!s.previous.model)return fail(RNN_STALE,"No previous revision");
        std::swap(s.active,s.previous);
        return s.active.id;
    });
}
Id RNN_ActiveVersion(Id id) {
    return guard([&]()->Id {Lock lock(registry);return session(id).active.id;});
}
int RNN_Export(Id s,Id version,uint8_t* data,int size) {
    return guard([&] {return copy(serialize(revision(s,version)->state),data,size,false);});
}
int RNN_DescribeGraph(Id s,Id version,uint8_t* data,int size) {
    return guard([&] {return copy(graph(revision(s,version)->state),data,size,false);});
}
int RNN_ReadTensor(Id s,Id version,int layer,int field,int offset,double* data,int count) {
    return guard([&]()->int {
        auto model=revision(s,version);
        const auto& block=tensor(model->state,layer,field);
        check(offset>=0 && size_t(offset)<=block.size() && count>=0,"Invalid tensor range");
        if(!count)return int(block.size());
        check(data && size_t(count)<=block.size()-offset,"Tensor read exceeds buffer");
        std::copy_n(block.data()+offset,count,data);
        return count;
    });
}
Id RNN_Submit(Id s,Id origin,const double* x,int nx) {
    return guard([&]()->Id {
        auto rev=active(s);
        check(nx==rev.model->state.input*rev.model->state.sequence,"Input window size mismatch");
        finite(x,nx);
        auto j=std::make_shared<Job>();
        j->origin=origin;j->data.x.assign(x,x+nx);
        return submit(s,rev,std::move(j));
    });
}
int RNN_TryRead(Id s,Id job,double* out,int count,int* required,Id* origin,Id* version) {
    return guard([&]()->int {
        auto j=lookup(s,job);
        if(!j)return RNN_UNKNOWN;
        check(!j->fit && required && origin && version && count>=0,"Invalid prediction output");
        *required=shape_of(s).outputs;*origin=j->origin;*version=j->version;
        int code=j->status.load();
        if(code!=RNN_OK)return code;
        if(!out || count<*required)return RNN_BUFFER;
        std::copy(j->output.begin(),j->output.end(),out);
        return RNN_OK;
    });
}
Id RNN_StartFit(Id s,const double* x,int nx,const double* y,int ny,int tr,int val,int device,int batch,
                double lr,int epochs,int patience,double target,int seed) {
    return guard([&]()->Id {
        return start(s,x,nx,y,ny,{tr,val,device,batch,lr,epochs,patience,target,unsigned(seed)});
    });
}
Id RNN_StartEvolution(Id s,const double* x,int nx,const double* y,int ny,int tr,int val,int device,int batch,
                      double lr,int epochs,int patience,double target,int seed,int pop,int gens,
                      int workers,double mutation,int topology) {
    return guard([&]()->Id {
        check(pop>=2,"Evolution needs at least two individuals");
        return start(s,x,nx,y,ny,{tr,val,device,batch,lr,epochs,patience,target,unsigned(seed),
                                 pop,gens,workers,mutation,topology});
    });
}
int RNN_Poll(Id s,Id job) {
    return guard([&]()->int {auto j=lookup(s,job);return j?j->status.load():int(RNN_UNKNOWN);});
}
int RNN_Cancel(Id s,Id job) {
    return guard([&]()->int {
        auto j=lookup(s,job);
        if(!j)return RNN_UNKNOWN;
        Lock lock(j->progress.mutex);
        if(j->status.load()==RNN_PENDING)j->progress.cancel.store(true);
        return RNN_OK;
    });
}
int RNN_Release(Id s,Id job) {
    return guard([&]()->int {
        JobPtr old;
        Lock lock(registry);
        auto& jobs=session(s).jobs;
        auto it=jobs.find(job);
        if(it==jobs.end())return RNN_UNKNOWN;
        if(it->second->status.load()==RNN_PENDING)return RNN_BUSY;
        old=std::move(it->second);jobs.erase(it);
        return RNN_OK;
    });
}
int RNN_ReadMetrics(Id s,Id job,double* out,int count) {
    return guard([&]()->int {
        auto j=lookup(s,job);
        if(!j)return RNN_UNKNOWN;
        if(!j->fit)return RNN_INVALID;
        if(!out || count<RNN_METRICS)return RNN_BUFFER;
        Lock lock(j->progress.mutex);
        const auto& m=j->progress.metrics;
        std::copy(m.begin(),m.end(),out);
        return RNN_OK;
    });
}
int RNN_History(Id s,Id job,int first,double* out,int count) {
    return guard([&]()->int {
        auto j=lookup(s,job);
        if(!j)return RNN_UNKNOWN;
        check(j->fit && first>=0 && out && count>=RNN_RECORD,"Invalid history request");
        Lock lock(j->progress.mutex);
        const auto& rows=j->progress.history;
        const int64_t end=int64_t(j->progress.metrics[9]);
        const int64_t base=end-int64_t(rows.size());
        if(first<base)return RNN_STALE;
        if(first>=end)return 0;
        int n=int(std::min<int64_t>(end-first,count/RNN_RECORD));
        for(int i=0;i<n;++i) {
            const auto& row=rows[size_t(first-base+i)];
            std::copy(row.begin(),row.end(),out+size_t(i)*RNN_RECORD);
        }
        return n;
    });
}
int RNN_GetJobError(Id s,Id job,uint8_t* buf,int length) {
    return guard([&]()->int {
        if(!s && !job)return copy(last_error,buf,length,true);
        auto j=lookup(s,job);
        if(!j)return RNN_UNKNOWN;
        const int state=j->status.load();
        return copy(state==RNN_FAILED?j->error:state==RNN_CANCELLED?"Cancelled":"",buf,length,true);
    });
}
} // extern C
