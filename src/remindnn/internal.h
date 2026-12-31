#pragma once
#include "RemindNN.h"
#include "graph_fit.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <memory>
#include <deque>
#include <random>
#include <string>
#include <vector>

namespace remind {
using Id=int64_t;
using Values=std::vector<double>;
using Net=dn::ModelState;
using Config=graphfit::Config;
using Engine=graphfit::Engine;
struct Shape { int steps, features, outputs; int stride() const { return steps*features; } };
struct Options {
    int train,valid,backend,batch;
    double rate;
    int epochs,patience;
    double target;
    unsigned seed;
    int population=1,generations=1,workers=1;
    double mutation=0;
    int topology=0;
};
struct Data { Values x,y; };
struct Result {
    std::shared_ptr<const Net> net;
    double loss=std::numeric_limits<double>::infinity(),rate=0;
    int gen=0,id=0,epoch=0,reason=0;
};
struct Progress {
    std::mutex mutex;
    std::atomic<bool> cancel{false};
    std::array<double,RNN_METRICS> metrics{};
    std::deque<std::array<double,RNN_RECORD>> history;
    Result best;
    int running=0;
};
struct Model {
    const Net state;
    std::unique_ptr<Engine> cpu;
    std::mutex lock;
    explicit Model(Net n);
    Values predict(const Values& input);
};
using ModelPtr=std::shared_ptr<Model>;
void check(bool valid,const char* why);
void validate(const Shape&,const Options&);
void validate(const Shape&,const Config&,int batch=1);
int parameters(const Net&);
Config describe(const Net&);
const graphfit::Floats& tensor(const Net&,int layer,int field);
std::string graph(const Net&);
std::string serialize(const Net&);
Net decode(Shape shape,const std::string& text);
Net make(Shape shape,const std::string& graph,unsigned seed);
void train(const Net&,const Options&,const Data&,Progress&);
bool has_cuda();
void probe_cuda();
std::unique_ptr<Engine> from_cuda(const Net&,int,unsigned,const double*,const double*,int);
} // namespace remind
