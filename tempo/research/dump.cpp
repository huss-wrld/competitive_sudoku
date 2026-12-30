// dump positions with child values for checking the Python port
#define NOMAIN
#include "train.cpp"
#include "search.hpp"
static void hex(u128 x){ printf("%llx%016llx ", (unsigned long long)(x>>64),(unsigned long long)x); }
int main(int ac,char**av){ net.load(av[1]); Rng rng(5);
 for(int i=0;i<60;i++){Game g;g.init(rng);while(!g.over()){
  if(rng()%4==0){ PairTab t; SS r; make_root(g,t,r); hex(g.s.E);hex(g.s.R[0]);hex(g.s.R[1]);printf("%d %d %d ",g.s.stm,g.s.diff,t.n);
   for(int k=0;k<t.n;k++)printf("%d ",t.cell[k]*10+t.val[k]); for(int c=0;c<81;c++)printf("%d",g.d.sol[c]); printf(" |");
   Fast F(net);F.counts(r.s); for(u128 m=r.s.mv(r.s.stm);m;m&=m-1){int c=lsb(m);SS y=r;splay(y,t,c);printf(" %.5f",-svalue(F,y,c));}
   {SS y=r;if(spass(y))printf(" %.5f",-svalue(F,y,-1));}
   if(pc(r.s.E)<=12){Exact X(t);printf(" # %d",X.go(r,-100,100));} printf("\n");}
  float b;step(g,rng()%3?choose(net,g,b,true):randmove(g,rng));}}}
