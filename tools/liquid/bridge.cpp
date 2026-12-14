// Native LAMMPS fix external for the single-element PCM EAM/FS kernels.
// One process, one GPU, isotropic NPT. The LAMMPS integrator remains in charge.
#include <cuda.h>
#include <nvrtc.h>
#include <lammps/library.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <cstdint>
#define OK(expr) do {int err=(expr); if(err){fprintf(stderr,"GPU failure %s %d\n",#expr,err);std::abort();}} while(0)
struct Runner {
    CUcontext context;
    CUmodule mod;
    CUstream stream;
    CUgraphExec graph;
    std::vector<CUdeviceptr> buffers;
    void* lmp;
    double *input,*output;
    int n;
    double minimum;
    CUdeviceptr buf(size_t size,void* data=nullptr){
        CUdeviceptr p;
        OK(cuMemAlloc(&p,size));
        buffers.push_back(p);
        if(data) {OK(cuMemcpyHtoD(p,data,size));}
        else {OK(cuMemsetD8(p,0,size));}
        return p;
    }
    template<typename... Args> void launch(const char* name,int blocks,Args... args) {
        CUfunction f;
        OK(cuModuleGetFunction(&f,mod,name));
        void* p[]={&args...};
        OK(cuLaunchKernel(f,blocks,1,1,256,1,1,0,stream,p,nullptr));
    }
    void setup(const char* src,int grid,int nr,int ne,float dr,float de,float rc,float skin,
               float* rho,float* embed,float* pair) {
        OK(cuInit(0));
        CUdevice device;
        OK(cuDeviceGet(&device,0));
        OK(cuDevicePrimaryCtxRetain(&context,device));
        OK(cuCtxSetCurrent(context));
        int major,minor;
        OK(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device));
        OK(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device));
        char arch[64]; snprintf(arch,sizeof(arch),"--gpu-architecture=sm_%d%d",major,minor);
        nvrtcProgram prog;
        OK(nvrtcCreateProgram(&prog,src,"eam.cu",0,nullptr,nullptr));
        const char* opts[]={arch,"--std=c++17"};
        if(nvrtcCompileProgram(prog,2,opts)){
            size_t len;nvrtcGetProgramLogSize(prog,&len);
            std::vector<char> log(len);
            nvrtcGetProgramLog(prog,log.data());fprintf(stderr,"%s",log.data());std::abort();
        }
        size_t len; OK(nvrtcGetCUBINSize(prog,&len));
        std::vector<char> image(len); OK(nvrtcGetCUBIN(prog,image.data()));
        OK(nvrtcDestroyProgram(&prog));
        OK(cuModuleLoadData(&mod,image.data()));
        OK(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
        size_t bytes=(3*n+3)*sizeof(double);
        OK(cuMemAllocHost((void**)&input,bytes)); OK(cuMemAllocHost((void**)&output,bytes));
        int cells=grid*grid*grid;
        auto in=buf(bytes),out=buf(bytes),x=buf(12*n),ref=buf(12*n),box=buf(12),origin=buf(12),
             old=buf(4),flag=buf(4),err=buf(4),binc=buf(4*cells),bins=buf(4*128*cells),
             ids=buf(12*n),nb=buf(4*256*n),cnt=buf(4*n),fp=buf(4*n),e=buf(8*n),w=buf(8*n),
             f=buf(12*n),r=buf(16*nr,rho),a=buf(16*ne,embed),p=buf(16*nr,pair);
        float radius=rc+skin;
        minimum=grid*radius+.0001;
        OK(cuCtxSynchronize());
        OK(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        OK(cuMemcpyHtoDAsync(in,input,bytes,stream));
        OK(cuMemsetD32Async(flag,0,1,stream));
        launch("check_list",(n+255)/256,in,x,ref,box,old,flag,n,rc,radius,err);
        launch("clear_cells",(cells+255)/256,binc,cells,flag,old,box);
        launch("fill_bins",(n+255)/256,x,origin,box,grid,grid,grid,n,n,radius,true,binc,bins,ids,err,flag);
        launch("make_neighbors",(n+255)/256,x,box,grid,grid,grid,n,n,radius*radius,true,binc,bins,ids,nb,cnt,err,flag,ref);
        launch("density_kernel",(n+7)/8,x,x,box,true,nb,cnt,n,n,0,r,nr,1.f/dr,a,ne,1.f/de,rc*rc,fp,fp,e,err);
        launch("force_kernel",(n+7)/8,x,x,box,true,nb,cnt,n,0,r,p,nr,1.f/dr,rc*rc,fp,fp,e,w,f,f,err);
        launch("finish",(n+255)/256,f,e,w,out,n,err);
        OK(cuMemcpyDtoHAsync(output,out,bytes,stream));
        CUgraph g;
        OK(cuStreamEndCapture(stream,&g));
        OK(cuGraphInstantiate(&graph,g,0));
        OK(cuGraphDestroy(g));
    }
    ~Runner(){
        OK(cuGraphExecDestroy(graph));
        for(auto p:buffers)OK(cuMemFree(p));
        OK(cuMemFreeHost(input));OK(cuMemFreeHost(output));
        OK(cuModuleUnload(mod));OK(cuStreamDestroy(stream));
        OK(cuDevicePrimaryCtxRelease(0));
    }
};
static void compute(void* obj,int64_t step,int n,int* tags,double** q,double** forces){
    auto& s=*static_cast<Runner*>(obj);
    if(n!=s.n || q[n-1]!=q[0]+3*(n-1) || forces[n-1]!=forces[0]+3*(n-1))std::abort();
    double lo[3],hi[3],xy,xz,yz; int flags[3],changed;
    lammps_extract_box(s.lmp,lo,hi,&xy,&yz,&xz,flags,&changed);
    for(int k=0;k<3;k++){
        double L=hi[k]-lo[k];
        if(!(L>s.minimum) || fabs(L-(hi[0]-lo[0]))>1.e-6 || !flags[k])std::abort();
        s.input[3*n+k]=L;
    }
    memcpy(s.input,q[0],24*n);
    OK(cuGraphLaunch(s.graph,s.stream));OK(cuStreamSynchronize(s.stream));
    if(s.output[3*n+2]!=0 || !std::isfinite(s.output[3*n+1]+s.output[3*n])){
        fprintf(stderr,"EAM error %.0f at %lld\n",s.output[3*n+2],(long long)step);std::abort();
    }
    memcpy(forces[0],s.output,24*n);
    double v=s.output[3*n+1]/3,vir[6]={v,v,v,0,0,0};
    lammps_fix_external_set_energy_global(s.lmp,"pcm",s.output[3*n]);
    lammps_fix_external_set_virial_global(s.lmp,"pcm",vir);
}
extern "C" Runner* attach(void* lmp,const char* src,int n,int grid,int nr,int ne,
                           float dr,float de,float rc,float skin,float* rho,float* embed,float* pair){
    Runner* s=new Runner;
    s->lmp=lmp;s->n=n;s->setup(src,grid,nr,ne,dr,de,rc,skin,rho,embed,pair);
    lammps_set_fix_external_callback(lmp,"pcm",compute,s);return s;
}
extern "C" void release(Runner* p){delete p;}
