#include "internal.h"
#include "MQL5GPULibrary.h"
#include <windows.h>
#include <filesystem>
#include <chrono>
#include <thread>

namespace remind {
namespace {
std::filesystem::path module_path() {
    HMODULE self=nullptr;
    wchar_t file[32768];
    if(!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                         reinterpret_cast<LPCWSTR>(&RNN_GetAbiVersion),&self))
        throw std::runtime_error("Unknown RemindNN DLL handle");
    const auto length=GetModuleFileNameW(self,file,32768);
    if(!length || length>=32768)throw std::runtime_error("Unknown RemindNN DLL path");
    return std::filesystem::path(file).parent_path()/L"RemindNN-CUDA"/L"RemindNN.Device.dll";
}
struct Library {
    HMODULE h=LoadLibraryExW(module_path().c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
    Library() {
        if(!h)throw std::runtime_error("Cannot load RemindNN-CUDA/RemindNN.Device.dll or its CUDA dependencies (Win32 "+
                                       std::to_string(GetLastError())+")");
    }
    ~Library(){FreeLibrary(h);}
    template<class T> T get(const char* name) {
        auto p=GetProcAddress(h,name);
        if(!p)throw std::runtime_error(std::string("Incomplete CUDA module: ")+name);
        return reinterpret_cast<T>(p);
    }
};
class Gpu final:public Engine {
    Library dll;
#define LOAD(f) decltype(&DN_##f) f=dll.get<decltype(&DN_##f)>("DN_" #f)
    LOAD(Create); LOAD(Free); LOAD(GetError); LOAD(GetVersion); LOAD(UseExternalRate);
    LOAD(LoadState); LOAD(SetMiniBatchSize); LOAD(LoadBatch); LOAD(TrainAsync);
    LOAD(GetTrainingStatus); LOAD(StopTraining); LOAD(PredictBatch); LOAD(GetProgressLR);
    LOAD(SnapshotWeights); LOAD(RestoreWeights); LOAD(SaveState); LOAD(GetState);
#undef LOAD
    int h=0;
    Shape shape;
    void ok(int result) {
        if(result)return;
        short msg[512]{};
        GetError(msg,512);
        char text[2048]{};
        WideCharToMultiByte(CP_UTF8,0,reinterpret_cast<wchar_t*>(msg),-1,text,sizeof(text),nullptr,nullptr);
        throw std::runtime_error(std::string("CUDA operation failed: ")+text);
    }
public:
    Gpu(const Net& model,int batch,unsigned seed,const double* x,const double* y,int n):
        shape{model.sequence,model.input,model.output} {
        if(GetVersion()!=20300)throw std::runtime_error("Unsupported CUDA module ABI");
        h=Create();
        ok(h>0);
        try {
            ok(LoadState(h,serialize(model).c_str()));
            ok(UseExternalRate(h,static_cast<int>(seed)));
            ok(SetMiniBatchSize(h,batch));
            ok(LoadBatch(h,x,y,n,shape.stride(),shape.outputs,0));
        } catch(...) {Free(h);throw;}
    }
    ~Gpu(){Free(h);}
    void epoch() override {throw std::logic_error("Managed CUDA requires an explicit learning rate");}
    void train_epoch(double rate,const std::atomic<bool>& cancel) override {
        if(cancel.load())return;
        ok(TrainAsync(h,1,0,rate,0));
        int status;
        while((status=GetTrainingStatus(h))==1) {
            if(cancel.load()) {StopTraining(h);return;}
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ok(status==2);
        if(!cancel.load() && float(GetProgressLR(h))!=float(rate))
            throw std::runtime_error("Device did not honor requested learning rate");
    }
    void predict(const double* x,int n,double* y) override {
        ok(PredictBatch(h,x,n,shape.stride(),0,y));
    }
    void save_best() override {ok(SnapshotWeights(h));}
    void restore_best() override {ok(RestoreWeights(h));}
    Net weights() override {
        int n=SaveState(h);
        ok(n>1 && n<=335544321);
        std::vector<char> checkpoint(n);
        ok(GetState(h,checkpoint.data(),n));
        return decode(shape,checkpoint.data());
    }
};
} // namespace
bool has_cuda() {
    std::error_code ec;
    return std::filesystem::is_regular_file(module_path(),ec);
}
void probe_cuda() {
    auto state=make({1,1,1},"Dense 2 tanh 0 concat -1",7);
    double x=.2,y=.3,p=0;
    Gpu gpu(state,1,7,&x,&y,1);
    gpu.predict(&x,1,&p);
    if(!std::isfinite(p))throw std::runtime_error("Invalid response from CUDA device");
}
std::unique_ptr<Engine> from_cuda(const Net& net,int batch,unsigned seed,const double* x,const double* y,int n) {
    return std::make_unique<Gpu>(net,batch,seed,x,y,n);
}
} // namespace remind
