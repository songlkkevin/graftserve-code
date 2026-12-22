#pragma once
template<int Method,int Height,int Steps,int Parts,int Stripes=1>
__global__ __launch_bounds__(128,(Stripes==1?6:3)) void prefetched(Problem p) {
    constexpr int T=(Height+7)/8, stride=Height*16;
    constexpr int count=Steps*Stripes;
    static_assert(Stripes==1 || (Parts==1 && Height>=8),"Invalid register tile");
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int model=group_id(p);
    const int stripe=(tile_id(p)*(4/Parts)+warp/Parts)*Stripes;
    if(stripe>=p.n/16) return; // a full warp, or the full CTA when Parts=4
    const Item& item=p.models[model];
    int length=p.d/(16*Parts), start=(warp%Parts)*length;
    int first=(stripe*(p.d/16)+start)*32+lane;
    Acc acc[Stripes][T]={};
    for(int t=0;t<length;t+=Steps) {
        uint2 q[count],prefix[count];
        U high[count];
        Fragment a[count];
        #pragma unroll
        for(int j=0;j<count;j++) {
            int i=first+(t+j/Stripes)*32+(j%Stripes)*(p.d*2);
            q[j]=issue_pair(item.delta+8*i);
        }
        #pragma unroll
        for(int j=0;j<count;j++) {
            int i=first+(t+j/Stripes)*32+(j%Stripes)*(p.d*2);
            if constexpr(Method==DIRECT12)
                high[j]=__ldg(reinterpret_cast<const U*>(item.delta+p.n*p.d)+i);
            else if constexpr(Method==ANCHOR)
                prefix[j]=issue_pair(p.root+8*i);
            else a[j]=Fragment::load(p.root+16*i);
        }
        #pragma unroll
        for(int j=0;j<count;j++) {
            if constexpr(Method==DIRECT12) a[j]=expand_r12(item.delta,q[j],high[j]);
            else {
                if constexpr(Method==ANCHOR) a[j]=expand_anchor(prefix[j]);
                a[j]=expand_half(item.delta,q[j],a[j]);
            }
        }
        #pragma unroll
        for(int j=0;j<Steps;j++) {
            int col=start+t+j;
            if constexpr(Height==1) {
                auto b=reinterpret_cast<const U*>(item.x)+col*8+lane%4;
                acc[0][0].mma(a[j],b[0],b[4]);
            } else if constexpr(Stripes==1) {
                consume_x<T>(p,model,col,lane,acc[0],a[j]);
            } else if constexpr(T==1) {
                auto x=reinterpret_cast<const uint2*>(p.packed_x)[model*p.d*2+col*32+lane];
                #pragma unroll
                for(int r=0;r<Stripes;r++) acc[r][0].mma(a[j*Stripes+r],x.x,x.y);
            } else {
                #pragma unroll
                for(int u=0;u<T/2;u++) {
                    uint4 x=p.packed_x[((model*(p.d/16)+col)*(T/2)+u)*32+lane];
                    #pragma unroll
                    for(int r=0;r<Stripes;r++) {
                        acc[r][u*2].mma(a[j*Stripes+r],x.x,x.y);
                        acc[r][u*2+1].mma(a[j*Stripes+r],x.z,x.w);
                    }
                }
            }
        }
    }

    __shared__ float sums[Parts==1?1:Parts*stride];
    #pragma unroll
    for(int t=0;t<T;t++) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            int token=t*8+2*(lane%4)+j%2;
            int row=lane/4+(j/2)*8;
            if constexpr(Parts==1) {
                #pragma unroll
                for(int r=0;r<Stripes;r++)
                    if(token<item.rows) put(item.y,token*p.n+(stripe+r)*16+row,acc[r][t].v[j]);
            } else if(Height!=1 || token==0) {
                sums[warp*stride+swizzle(token*16+row)]=acc[0][t].v[j];
            }
        }
    }
    if constexpr(Parts>1) {
        __syncthreads();
        #pragma unroll
        for(int i=threadIdx.x;i<stride;i+=128) {
            int token=i/16;
            if(token>=item.rows) continue;
            float v=0;
            #pragma unroll
            for(int j=0;j<Parts;j++) v+=sums[j*stride+swizzle(i)];
            put(item.y,token*p.n+stripe*16+i%16,v);
        }
    }
}

template<int Method,int Height,int Parts>
void issue(Problem p,int u,cudaStream_t st) {
    int stripes=4/Parts;
    dim3 grid=tile_grid(p,1,(p.n/16+stripes-1)/stripes);
    if(u==2) prefetched<Method,Height,2,Parts><<<grid,128,0,st>>>(p);
    if(u==4) prefetched<Method,Height,4,Parts><<<grid,128,0,st>>>(p);
    if constexpr(Height<=8)
        if(u==8) prefetched<Method,Height,8,Parts><<<grid,128,0,st>>>(p);
}

template<int Method,int Height,int Stripes>
void issue_stripes(Problem p,int u,cudaStream_t st) {
    dim3 grid=tile_grid(p,1,(p.n/(16*Stripes)+3)/4);
    if(u==1) prefetched<Method,Height,1,1,Stripes><<<grid,128,0,st>>>(p);
    if(u==2) prefetched<Method,Height,2,1,Stripes><<<grid,128,0,st>>>(p);
    if constexpr(Stripes==2)
        if(u==4) prefetched<Method,Height,4,1,Stripes><<<grid,128,0,st>>>(p);
}

template<int Method,int Height>
void pipeline(Problem p,int u,int parts,cudaStream_t st) {
    if constexpr(Height!=1) {
        transpose_inputs<Height><<<dim3((p.d/16+3)/4,p.k),128,0,st>>>(p);
        if(p.tile_n==32) return issue_stripes<Method,Height,2>(p,u,st);
        if(p.tile_n==64) return issue_stripes<Method,Height,4>(p,u,st);
    }
    if(parts==1) issue<Method,Height,1>(p,u,st);
    else issue<Method,Height,4>(p,u,st);
}
template<int Height>
void run_pipeline(Problem p,int method,int u,int parts,cudaStream_t st) {
    if(method==DIRECT12) pipeline<DIRECT12,Height>(p,u,parts,st);
    if(method==HALF_PTR) pipeline<HALF_PTR,Height>(p,u,parts,st);
    if(method==ANCHOR) pipeline<ANCHOR,Height>(p,u,parts,st);
}
