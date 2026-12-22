#pragma once
// One CTA owns a 16-row stripe and all its K partitions. Sum the FP32
// partitions in the same increasing order as reduce(), without HBM scratch.
// Height 0 uses the original X directly for up to eight tokens.
// With Wide=true the accumulator dimension indexes N stripes of one model.
// In that case all fragments in an iteration consume the very same X tile.
template<int Method,int G,int Steps,int Height,bool RootFirst=false,bool Wide=false>
__global__ void block_linear(Problem p) {
    extern __shared__ float sums[];
    constexpr int rows=Height?Height:8;
    constexpr int T=(rows+7)/8;
    constexpr int stride=G*rows*16;
    const int w=threadIdx.x/32,lane=threadIdx.x%32,parts=blockDim.x/32;
    const int first=group_id(p)*(Wide?1:G);
    const int tiles=p.d/(16*parts), start=w*tiles;
    const int out_strip=tile_id(p)*(Wide?G:1);
    const int begin=out_strip*(p.d/16)+start;
    Acc acc[G][T]={};
    RegisterDecoder decoder[G];
    for(int group=0;group<tiles;group+=Steps) {
        #pragma unroll
        for(int sub=0;sub<Steps;sub++) {
            const int it=group+sub;
            int tile=begin+it;
            Fragment root;
            if constexpr(!Wide) {
                if constexpr(Method==DIRECT12) root=r12_tile(p.models[first].delta,tile,lane,p.n*p.d);
                else if constexpr(Method==ANCHOR) root=anchor_tile(p.root,tile,lane);
                else if constexpr(Method&ROOT12) root=r12_tile(p.root,tile,lane,p.n*p.d);
                else root=Fragment::load(p.root+512*tile+16*lane);
            }
            #pragma unroll
            for(int g=0;g<G;g++) {
                const int id=first+(Wide?0:g);
                const Item& item=p.models[id];
                const int pos=tile+(Wide?g*(p.d/16):0);
                if constexpr(Wide) {
                    if constexpr(Method==DIRECT12) root=r12_tile(item.delta,pos,lane,p.n*p.d);
                    else root=Fragment::load(p.root+512*pos+16*lane);
                }
                Fragment a=root;
                if constexpr(Method==ANS8R) {
                    a=decoder[g].next(item.delta,pos,root,lane,p.n*p.d);
                } else if constexpr(Method!=DIRECT12) {
                    if(!RootFirst || g!=0)
                        a=fixed_tile<Method&15>(item.delta,pos,root,lane,p.n*p.d);
                }
                if constexpr(Height<8) {
                    int token=Height==1?0:(lane/4<item.rows?lane/4:0);
                    const U *b=reinterpret_cast<const U*>(item.x)+token*(p.d/2)+(start+it)*8+lane%4;
                    acc[g][0].mma(a,b[0],b[4]);
                } else consume_x<T>(p,id,start+it,lane,acc[g],a);
            }
        }
    }
    #pragma unroll
    for(int g=0;g<G;g++) {
        float *a=sums+stride*w+g*rows*16;
        if constexpr(Height==1) {
            if(lane%4==0) {
                a[lane/4]=acc[g][0].v[0];
                a[lane/4+8]=acc[g][0].v[2];
            }
        } else {
            #pragma unroll
            for(int t=0;t<T;t++) {
                #pragma unroll
                for(int j=0;j<4;j++)
                    a[swizzle((t*8+lane%4*2+j%2)*16+lane/4+j/2*8)]=acc[g][t].v[j];
            }
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<stride;i+=blockDim.x) {
        const int g=i/(16*rows);
        const Item& item=p.models[first+(Wide?0:g)];
        const int token=(i/16)%rows;
        if(Height!=1 && token>=item.rows) continue;
        const int source=Height==1?i:swizzle(i);
        float v=0;
        #pragma unroll 4
        for(int s=0;s<parts;s++) v+=sums[s*stride+source];
        put(item.y,token*p.n+(out_strip+(Wide?g:0))*16+(i%16),v);
    }
}

template<int Method,int Height,int Stripes>
void stripe_launch(Problem p,int u,int parts,cudaStream_t st) {
    dim3 grid=tile_grid(p,1,p.n/(16*Stripes));
    int bytes=parts*Height*16*Stripes*sizeof(float);
    if(u==1) block_linear<Method,Stripes,1,Height,false,true><<<grid,32*parts,bytes,st>>>(p);
    else block_linear<Method,Stripes,2,Height,false,true><<<grid,32*parts,bytes,st>>>(p);
}

template<int Height>
void wide(Problem p,int method,int u,int parts,cudaStream_t st) {
    if constexpr(Height>1)
        transpose_inputs<Height><<<dim3((p.d/16+3)/4,p.k),128,0,st>>>(p);
    if(method==DIRECT12) {
        if(p.tile_n==32) stripe_launch<DIRECT12,Height,2>(p,u,parts,st);
        else stripe_launch<DIRECT12,Height,4>(p,u,parts,st);
    } else {
        if(p.tile_n==32) stripe_launch<HALF_PTR,Height,2>(p,u,parts,st);
        else stripe_launch<HALF_PTR,Height,4>(p,u,parts,st);
    }
}

template<int Method,int G,int Height>
void launch_block(Problem p,int u,int parts,cudaStream_t st) {
    dim3 grid=tile_grid(p,G,p.n/16);
    int shared=parts*G*16*(Height?Height:8)*sizeof(float);
    if(u==1) block_linear<Method,G,1,Height><<<grid,32*parts,shared,st>>>(p);
    if(u==2) block_linear<Method,G,2,Height><<<grid,32*parts,shared,st>>>(p);
    if constexpr(Height<8 || ((Method==HALF_PTR || Method==DIRECT12) && Height==8 && G<=2)
                 || ((Method==ANS8R || Method==ANCHOR) && G==1 && Height==8)) {
        if(u==4) block_linear<Method,G,4,Height><<<grid,32*parts,shared,st>>>(p);
    }
    if constexpr(Method==HALF_PTR && (Height==1 || Height==8) && G==1)
        if(u==8) block_linear<Method,G,8,Height><<<grid,32*parts,shared,st>>>(p);
}

// The independent control charges and reads only its own compressed weights.
// It shares input packing, MMA instructions and FP32 reduction with U8S.
template<int Height>
void direct_block(Problem p,int u,int parts,cudaStream_t st) {
    if constexpr(Height>1)
        transpose_inputs<Height><<<dim3((p.d/16+3)/4,p.k),128,0,st>>>(p);
    launch_block<DIRECT12,1,Height>(p,u,parts,st);
}

template<int Method,int Height>
void blocks(Problem p,int g,int u,int parts,cudaStream_t st) {
    if constexpr(Height>=8)
        transpose_inputs<Height><<<dim3((p.d/16+3)/4,p.k),128,0,st>>>(p);
    if(g==1) launch_block<Method,1,Height>(p,u,parts,st);
    if(g==2) launch_block<Method,2,Height>(p,u,parts,st);
    if(g==4) launch_block<Method,4,Height>(p,u,parts,st);
}

template<int Method>
void launch_fixed(Problem p,int g,int u,int m,int parts,cudaStream_t st) {
    if(m==1) return blocks<Method,1>(p,g,u,parts,st);
    if constexpr((Method&15)==HALF_PTR || Method==PTR) {
        if(p.packed_x) {
            if(m<=8) return blocks<Method,8>(p,g,u,parts,st);
            if(m<=16) return blocks<Method,16>(p,g,u,parts,st);
            return blocks<Method,32>(p,g,u,parts,st);
        }
    }
    blocks<Method,0>(p,g,u,parts,st);
}

// All participants in the same CTA. The first is the unmodified root for
// G=1,2,4,5. G=8 uses eight independent leaves (synthetic in this suite).
template<int G,int Height>
void whole_block(Problem p,int u,int parts,cudaStream_t st) {
    dim3 grid=tile_grid(p,G,p.n/16);
    if constexpr(Height==8)
        transpose_inputs<8><<<dim3((p.d/16+3)/4,p.k),128,0,st>>>(p);
    int shared=parts*G*16*Height*sizeof(float);
    if(u==1) block_linear<HALF_PTR,G,1,Height,(G!=8)><<<grid,32*parts,shared,st>>>(p);
    if(u==2) block_linear<HALF_PTR,G,2,Height,(G!=8)><<<grid,32*parts,shared,st>>>(p);
}
template<int Height>
void whole(Problem p,int u,int parts,cudaStream_t st) {
    if(p.k==1) whole_block<1,Height>(p,u,parts,st);
    if(p.k==2) whole_block<2,Height>(p,u,parts,st);
    if(p.k==4) whole_block<4,Height>(p,u,parts,st);
    if(p.k==5) whole_block<5,Height>(p,u,parts,st);
    if(p.k==8) whole_block<8,Height>(p,u,parts,st);
}
