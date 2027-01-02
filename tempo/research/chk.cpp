
#define NOMAIN
#include "train.cpp"
int main(){ net.load("n1.bin"); Rng rng(3); double mx=0; long k=0;
 for(int i=0;i<100;i++){Game g;g.init(rng);while(!g.over()){ Fast F(net);F.counts(g.s);u128 dd[10];
  for(u128 m=g.mv(g.s.stm);m;m&=m-1){int c=lsb(m);State t=g.s;t.play(c);dead_after(g.d,c,t.E,dd);float a=term_or_net(net,t,dd),b=F.value(t,dd,c);mx=std::max(mx,(double)std::fabs(a-b));k++;}
  float b;step(g,rng()%3?choose(net,g,b,true):randmove(g,rng));}}
 printf("max difference %.2e over %ld evals\n",mx,k);}
