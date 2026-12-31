#include "graph_fit.h"
#include <algorithm>
#include <fstream>
#include <sstream>

namespace graphfit {
Config read(const std::filesystem::path& path,int features,int horizons) {
    std::ifstream file(path);
    return parse(file,features,horizons);
}

Config parse(std::istream& file,int features,int horizons) {
    std::string line,backend,junk;
    Config c;
    if(!std::getline(file,line))throw std::invalid_argument("Missing network configuration");
    std::istringstream first(line);first.imbue(std::locale::classic());
    if(!(first>>backend>>c.batch>>c.rate) || (first>>junk) || (backend!="cpu" && backend!="cuda") ||
       c.batch<1 || c.batch>4096 || !(c.rate>0 && c.rate<=1))
        throw std::invalid_argument("Invalid backend, learning rate or minibatch");
    c.cuda=backend=="cuda";std::vector<int> widths;std::vector<dn::NodeSpec> specs;
    const std::vector<std::string> types={"LSTM","GRU","RNN","Dense","Identity"},acts={"linear","tanh","relu","sigmoid"};
    int64_t parameters=0;
    while(std::getline(file,line)) {
        if(line.find_first_not_of(" \t\r")==std::string::npos)continue;
        std::istringstream row(line);row.imbue(std::locale::classic());std::string type,act,merge;
        Layer l{};
        if(!(row>>type>>l.width>>act>>l.dropout>>merge) || c.layers.size()>=1024)
            throw std::invalid_argument("Invalid layer or maximum graph depth exceeded");
        l.type=int(std::find(types.begin(),types.end(),type)-types.begin());
        l.node.activation=int(std::find(acts.begin(),acts.end(),act)-acts.begin());l.node.merge=merge=="sum";
        if(l.type>=5 || l.node.activation>=4 || (l.type!=3 && l.node.activation) || (merge!="concat" && merge!="sum"))
            throw std::invalid_argument("Unknown layer, merge or activation");
        while(row>>junk) {
            size_t consumed=0;int parent=std::stoi(junk,&consumed);
            if(consumed!=junk.size())throw std::invalid_argument("Invalid parent index");
            l.node.parents.push_back(parent);
        }
        int in=dn::merged_width(l.node,features,widths);if(l.type==4 && l.width==0)l.width=in;
        if(!dn::layer(in,l.width,l.dropout) || (l.type==4 && l.width!=in))throw std::invalid_argument("Invalid layer shape or dropout");
        int64_t fan=int64_t(in)+(l.type<3?l.width:0);
        int gates=l.type==0?4:l.type==1?3:l.type==4?0:1;
        parameters+=(fan+1)*gates*l.width+(l.type==1?l.width:0);
        if(parameters>16777216)throw std::invalid_argument("Network exceeds the 64 MiB MT5 model limit");
        c.layers.push_back(l);widths.push_back(l.width);specs.push_back(l.node);
    }
    if(!dn::all_reach_output(specs,int(specs.size())-1))throw std::invalid_argument("Every layer must reach the final layer");
    if(parameters+(int64_t(widths.back())+1)*horizons>16777216)throw std::invalid_argument("Output exceeds the MT5 model limit");
    return c;
}
}
