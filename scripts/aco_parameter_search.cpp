#include <chrono>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <vector>
using namespace std;
using Order=vector<int>;
int n,ns,stride;
vector<int> offsets;
vector<double> edges,service;
double edge(int a,int b){return edges[a*stride+b];}
double score(const Order& o){
    thread_local vector<double> prev,next;
    prev.resize(ns);next.resize(ns);
    int c=o.front();
    for(int i=offsets[c];i<offsets[c+1];++i)prev[i]=edge(ns,i)+service[i];
    for(int k=1;k<n;++k){
        int b=o[k],a=o[k-1];
        for(int j=offsets[b];j<offsets[b+1];++j){
            double best=INFINITY;
            for(int i=offsets[a];i<offsets[a+1];++i)best=min(best,prev[i]+edge(i,j));
            next[j]=best+service[j];
        }
        prev.swap(next);
    }
    double best=INFINITY;c=o.back();
    for(int i=offsets[c];i<offsets[c+1];++i)best=min(best,prev[i]+edge(i,ns));
    return best;
}
int main(int argc,char**argv){
    const bool save_orders = argc == 5 && std::string(argv[4]) == "--turn-study";
    if(argc != 4 && !save_orders)return 1;
    ifstream in(argv[1]);ofstream out(argv[2]);ifstream draws(argv[3],ios::binary);
    double eps,initial;in>>n>>ns>>eps>>initial;stride=ns+1;
    offsets.push_back(0);for(int i=0,x;i<n;i++){in>>x;offsets.push_back(offsets.back()+x);}
    service.resize(ns);for(auto& x:service)in>>x;
    Order base(n);for(auto &x:base)in>>x;
    edges.resize(stride*stride);for(auto &x:edges)in>>x;
    if(!in||!draws||abs(initial-score(base))>1e-6||n>120)return 2;
    if(save_orders) out<<"seed,objective,order\n";
    else out<<"alpha,beta,evaporation,seed,metres,order_evaluations,search_seconds\n";
    out<<setprecision(17);
    vector<double> h((n+1)*n);
    for(int a=0;a<=n;a++)for(int b=0;b<n;b++){
        double v=INFINITY;
        for(int i=(a==n?ns:offsets[a]);i<(a==n?ns+1:offsets[a+1]);i++)
            for(int j=offsets[b];j<offsets[b+1];j++)v=min(v,edge(i,j));
        h[a*n+b]=max(eps,v);
    }
    for(int seed=0;seed<(save_orders ? 3 : 50);seed++){
        vector<double> randoms(240*119);
        draws.read(reinterpret_cast<char*>(randoms.data()),randoms.size()*sizeof(double));if(!draws)return 3;
        for(int alpha : {0,1,2}) for(int beta : {1,2,4}) for(double evaporation : {0.05,0.2,0.5}) {
            if(save_orders && (alpha!=1 || beta!=2 || evaporation!=0.2)) continue;
            Order best_order=base;
            constexpr int ants = 12;
            auto begin=chrono::steady_clock::now(); vector<double> trail(h.size(),1.),weights(n);double best=initial;int eval=1,draw=0;
            for(int it=0;it<240/ants;it++){
                map<Order,double> seen;Order winner;double win=INFINITY;
                for(int ant=0;ant<ants;ant++){
                    Order rem(n),o; iota(rem.begin(),rem.end(),0);int last=n;
                    while(rem.size()>1){
                        double scale=INFINITY;for(int j:rem)scale=min(scale,h[last*n+j]);
                        double total=0;for(size_t i=0;i<rem.size();i++){
                            int j=rem[i];
                            double tau=trail[last*n+j], eta=scale/h[last*n+j];
                            double pheromone=alpha==0 ? 1.0 : (alpha==1 ? tau : tau*tau);
                            double heuristic=eta;
                            if(beta>=2) heuristic*=heuristic;
                            if(beta==4) heuristic*=heuristic;
                            total+=pheromone*heuristic;
                            weights[i]=total;
                        }
                        int at=upper_bound(weights.begin(),weights.begin()+rem.size()-1,randoms[draw++]*total)-weights.begin();
                        last=rem[at];o.push_back(last);rem.erase(rem.begin()+at);
                    }
                    o.push_back(rem.front());
                    if(seen.count(o))continue;
                    double v=score(o);seen[o]=v;eval++;
                    if(v<win){win=v;winner=o;}
                    if(v<best-1e-9){best=v;if(save_orders)best_order=o;}
                }
                for(auto &t:trail)t=max(1e-6,(1.0-evaporation)*t);
                int last=n;for(int j:winner){trail[last*n+j]+=1.;last=j;}
            }
            if(save_orders){
                out<<seed<<','<<best<<',';
                for(int k=0;k<n;k++)out<<(k?" ":"")<<best_order[k];
                out<<'\n';
                continue;
            }
            out<<alpha<<','<<beta<<','<<evaporation<<','<<seed<<','<<best<<','<<eval<<','<<chrono::duration<double>(chrono::steady_clock::now()-begin).count()<<'\n';
        }
    }
    return !in||!out;
}
