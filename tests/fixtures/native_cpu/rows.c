#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
typedef void (*rerank_fn)(const float *,size_t,const uint8_t *,size_t,float *,size_t,size_t,size_t,float,float);
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    void *h=dlopen(argv[1],RTLD_NOW);if(!h) return 3;
    rerank_fn f=(rerank_fn)dlsym(h,"noesis_q8_batch_rerank");if(!f) return 4;
    printf("q8=%p\n",(void*)f);
    enum{rows=8,cols=64};float q[cols],out[rows];uint8_t bank[rows*cols];
    for(size_t i=0;i<cols;i++)q[i]=2;
    for(size_t i=0;i<rows*cols;i++)bank[i]=3;
    for(int repeat=0;repeat<2;repeat++) {
        f(q,cols,bank,sizeof(bank),out,rows,rows,cols,0.5,-1);
        for(size_t i=0;i<rows;i++)if(out[i]!=128) return 5;
    }
    // Fewer than a vector's worth of data never needs ISA discovery.
    for (size_t i=0; i<2; i++) {
        f(q,15,bank,rows*15,out,rows,rows,15,0.5,-1);
        for(size_t j=0;j<rows;j++)if(out[j]!=30) return 6;
    }
    dlclose(h);return 0;
}
