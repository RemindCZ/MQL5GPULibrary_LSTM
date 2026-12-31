#include "internal.h"
#include <sstream>
#include <iomanip>

namespace remind {
void check(bool valid,const char* why) {
    if(!valid)throw std::invalid_argument(why);
}
void validate(const Shape& s,const Config& cfg,int batch) {
    std::vector<int> widths;
    int64_t total=0,scratch=0;
    for(const auto& l:cfg.layers) {
        const int in=dn::merged_width(l.node,s.features,widths),h=l.width;
        check(dn::layer(in,h,l.dropout) && (l.type!=4 || in==h),"Incompatible layer dimensions");
        const int gates=l.type==0?4:l.type==1?3:l.type==4?0:1;
        total+=(int64_t(in)+(l.type<3?h:0)+1)*h*gates+(l.type==1?h:0);
        scratch+=int64_t(s.steps)*(int64_t(in)+(gates+9LL)*h);
        check(scratch<=67108864 && scratch*batch<=536870912,"Sequence workspace limit exceeded");
        check(total<=16777216,"Parameter budget exceeded");
        widths.push_back(h);
    }
    check(!widths.empty() && total+int64_t(widths.back()+1)*s.outputs<=16777216,
          "Empty or oversized graph");
}
Config describe(const Net& n) {
    Config cfg;
    for(const auto& l:n.layers)
        cfg.layers.push_back({l.type<3 ? 2-l.type:l.type,l.hidden,l.dropout,l.node});
    return cfg;
}
int parameters(const Net& n) {
    size_t k=n.bias.size()+n.weights.size();
    for(const auto& l:n.layers)
        k+=l.weights.size()+l.bias.size()+l.candidate_x.size()+l.candidate_h.size()+l.bias_x.size()+l.bias_h.size();
    return int(k);
}
const graphfit::Floats& tensor(const Net& n,int i,int f) {
    check(i>=0 && size_t(i)<=n.layers.size() && f>=0 && f<=5,"Invalid tensor coordinates");
    if(size_t(i)==n.layers.size()) {
        check(f<2,"Readout has only weights and bias");
        return f==0?n.weights:n.bias;
    }
    const auto& l=n.layers[i];
    const graphfit::Floats* list[]={&l.weights,&l.bias,&l.candidate_x,&l.candidate_h,&l.bias_x,&l.bias_h};
    return *list[f];
}
std::string graph(const Net& n) {
    static const char* names[]={"RNN","GRU","LSTM","Dense","Identity"};
    static const char* act[]={"linear","tanh","relu","sigmoid"};
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s<<std::setprecision(std::numeric_limits<float>::max_digits10);
    for(const auto& l:n.layers) {
        s<<names[l.type]<<' '<<l.hidden<<' '<<act[l.node.activation]<<' '<<l.dropout
         <<' '<<(l.node.merge?"sum":"concat");
        for(int p:l.node.parents)s<<' '<<p;
        s<<'\n';
    }
    return s.str();
}
std::string serialize(const Net& n) {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s<<std::setprecision(std::numeric_limits<float>::max_digits10);
    auto values=[&](const graphfit::Floats& f) {
        for(float x:f) {
            if(!std::isfinite(x))throw std::runtime_error("Non-finite model parameter");
            s<<x<<' ';
        }
        s<<'\n';
    };
    s<<"SEQMODEL_V4\nSEQ_LEN "<<n.sequence<<"\nINPUT "<<n.input<<"\nLAYERS "<<n.layers.size()<<'\n';
    for(const auto& l:n.layers) {
        s<<l.type<<' '<<l.input<<' '<<l.hidden<<' '<<l.dropout<<"\nNODE "
         <<l.node.activation<<' '<<l.node.merge<<' '<<l.node.parents.size();
        for(int p:l.node.parents)s<<' '<<p;
        s<<'\n'<<l.weights.size()<<' '<<l.bias.size()<<'\n';
        values(l.weights);values(l.bias);
        if(l.type==1) {
            s<<l.candidate_x.size()<<' '<<l.candidate_h.size()<<' '<<l.bias_x.size()<<' '<<l.bias_h.size()<<'\n';
            values(l.candidate_x);values(l.candidate_h);values(l.bias_x);values(l.bias_h);
        }
    }
    s<<"OUTPUT_NODE "<<n.output_node<<"\nOUTPUT "<<n.output_input<<' '<<n.output<<'\n';
    values(n.weights);values(n.bias);
    return s.str();
}
Net decode(Shape shape,const std::string& text) {
    check(text.rfind("SEQMODEL_V4",0)==0 || text.rfind("SEQMODEL_V3",0)==0,"Expected a V4 or V3 checkpoint");
    std::istringstream input(text);
    Net n=dn::read_checkpoint(input);
    if(!n.graph) {
        n.graph=true;
        n.input=n.layers.front().input;
        for(int i=0;i<int(n.layers.size());++i)n.layers[i].node.parents={i-1};
    }
    check(n.sequence==shape.steps && n.input==shape.features && n.output==shape.outputs,
          "Checkpoint shape differs from session");
    validate(shape,describe(n));
    return n;
}
Net make(Shape shape,const std::string& text,unsigned seed) {
    std::istringstream input("cpu 1 0.001\n"+text);
    auto cfg=graphfit::parse(input,shape.features,shape.outputs);
    cfg.seed=seed;
    validate(shape,cfg);
    return graphfit::initialize(cfg,shape.steps,shape.features,shape.outputs);
}
Model::Model(Net n):state(std::move(n)),cpu(graphfit::from_cpu(state,1,0,nullptr,nullptr,0)) {
    // Refuse to publish a checkpoint that cannot run even a zero window.
    predict(Values(size_t(state.sequence)*state.input));
}
Values Model::predict(const Values& input) {
    std::lock_guard<std::mutex> guard(lock);
    Values y(state.output);
    cpu->predict(input.data(),1,y.data());
    for(double v:y)if(!std::isfinite(v))throw std::runtime_error("Non-finite prediction");
    return y;
}
} // namespace remind
