// Additional kernels used with PCM's single-element kernels.cu.
extern "C" __global__ void check_list(const double* q,float* x,const float* ref,
    float* box,const float* old,int* flag,int n,float rc,float radius,int* error){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const float L=float(q[3*n]),ratio=*old>0?L/(*old):0.f;
    float d2=0;
    for(int k=0;k<3;k++){
        if(!i)box[k]=L;
        float v=float(q[3*i+k]);
        x[3*i+k]=v;
        float d=delta(v-ref[3*i+k]*ratio,L,true); d2+=d*d;
    }
    if(!isfinite(d2))atomicExch(error,4);
    float gap=radius*ratio-rc-0.0002f;
    if(gap<=0 || 4*d2>=gap*gap)atomicExch(flag,1);
}
extern "C" __global__ void clear_cells(int* counts,int cells,const int* flag,float* old,const float* box){
    if(!*flag)return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cells)counts[i]=0;
    if(!i)*old=box[0];
}
extern "C" __global__ void finish(const float* f,const double* e,const double* w,double* out,int n,const int* err){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)for(int k=0;k<3;k++)out[3*i+k]=f[3*i+k];
    if(blockIdx.x)return;
    double E=0,W=0;
    for(int j=i;j<n;j+=blockDim.x){E+=e[j];W+=w[j];}
    __shared__ double a[8],b[8];
    E=warp_sum(E);W=warp_sum(W);
    if(i%32==0){a[i/32]=E;b[i/32]=W;}
    __syncthreads();
    if(!i){
        E=0;W=0;
        for(int j=0;j<8;j++){E+=a[j];W+=b[j];}
        out[3*n]=E;out[3*n+1]=W;out[3*n+2]=*err;
    }
}
