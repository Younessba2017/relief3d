// Relief3D. Rasterisation de gaussiennes elliptiques en tuiles, sur CPU.
// Entrée par point : u,v, covariance écran (xx,xy,yy), couleur RVB, opacité, profondeur.
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>
#include <array>
#ifdef _OPENMP
#include <omp.h>
#else
int omp_get_thread_num(){return 0;}
#endif
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

struct Ellipse {float u,v,xx,xy,yy,r,g,b,a,z;int l,t,h,d;};
constexpr int B=16;
constexpr int THREADS=5;
struct Pixel {float r=0,g=0,b=0,T=1;};

API float splat(int W,int H,int n,const float* pts,const float* target,float* image,float* grad){
    const int nx=(W+B-1)/B, ny=(H+B-1)/B;
    std::vector<std::vector<int>> bins(nx*ny);
    std::vector<Ellipse> e(n);
    std::vector<int> order(n);
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int a,int b){return pts[10*a+9]<pts[10*b+9];});
    for (int i:order){
        auto p=pts+10*i;
        if(p[9]<0.1f || p[8]<0.002f)continue;
        float det=p[2]*p[4]-p[3]*p[3];
        if(!(det>0))continue;
        float rx=3.25f*sqrtf(p[2]),ry=3.25f*sqrtf(p[4]);
        int l=std::max(0,(int)ceilf(p[0]-rx)),h=std::min(W,(int)floorf(p[0]+rx)+1);
        int t=std::max(0,(int)ceilf(p[1]-ry)),d=std::min(H,(int)floorf(p[1]+ry)+1);
        if(l>=h || t>=d)continue;
        e[i]={p[0],p[1],p[4]/det,-p[3]/det,p[2]/det,p[5],p[6],p[7],p[8],p[9],l,t,h,d};
        for(int y=t/B;y<=(d-1)/B;y++)for(int x=l/B;x<=(h-1)/B;x++)bins[y*nx+x].push_back(i);
    }
    std::vector<float> gs(target?THREADS*n*10:0,0.f);
    double loss=0;
    #pragma omp parallel for num_threads(THREADS) schedule(dynamic,4) reduction(+:loss)
    for(int tile=0;tile<nx*ny;tile++){
        const int L=tile%nx*B,Y=tile/nx*B;
        Pixel acc[B*B],ref[B*B],err[B*B];
        for(int pass=0;pass<(target?2:1);pass++){
            for(int i:bins[tile]){
                const Ellipse& s=e[i];
                int l=std::max(L,s.l),h=std::min(L+B,s.h),t=std::max(Y,s.t),d=std::min(Y+B,s.d);
                float v[9]={};
                for(int y=t;y<d;y++){
                    float dy=y-s.v;
                    for(int x=l;x<h;x++){
                        int j=(y-Y)*B+x-L;
                        Pixel& a=acc[j];
                        if(a.T<0.001f)continue;
                        float dx=x-s.u, qx=s.xx*dx+s.xy*dy,qy=s.xy*dx+s.yy*dy;
                        float r2=dx*qx+dy*qy;
                        if(r2>10.5625f)continue;
                        float G=expf(-0.5f*r2),o=G*s.a;
                        float w=o*a.T;
                        a.r+=s.r*w; a.g+=s.g*w; a.b+=s.b*w;
                        if(pass){
                            const Pixel& g=err[j]; const Pixel& f=ref[j];
                            float dp=g.r*s.r+g.g*s.g+g.b*s.b;
                            float rest=g.r*(f.r-a.r)+g.g*(f.g-a.g)+g.b*(f.b-a.b);
                            float da=(dp*a.T-rest/(1.f-o))*G;
                            float u=da*s.a;
                            v[0]+=u*qx; v[1]+=u*qy;
                            v[2]+=.5f*u*qx*qx; v[3]+=u*qx*qy; v[4]+=.5f*u*qy*qy;
                            v[5]+=g.r*w; v[6]+=g.g*w; v[7]+=g.b*w; v[8]+=da;
                        }
                        a.T*=1-o;
                    }
                }
                if(pass){
                    float* dst=gs.data()+(n*omp_get_thread_num()+i)*10;
                    for(int k=0;k<9;k++)dst[k]+=v[k];
                }
            }
            if(!pass)for(int y=Y;y<std::min(Y+B,H);y++)for(int x=L;x<std::min(L+B,W);x++){
                int j=(y-Y)*B+x-L, idx=(y*W+x)*3;
                auto a=acc[j];
                image[idx]=a.r; image[idx+1]=a.g; image[idx+2]=a.b;
                if(target){
                    ref[j]=a; acc[j]=Pixel{};
                    float g[3];
                    for(int c=0;c<3;c++){
                        float diff=image[idx+c]-target[idx+c];
                        float mag=sqrtf(diff*diff+0.0001f);
                        loss+=mag+.5f*diff*diff;
                        g[c]=diff/mag+diff;
                    }
                    err[j]={g[0],g[1],g[2],0};
                }
            }
        }
    }
    if(target)for(int i=0;i<n*10;i++){
        float sum=0;
        for(int j=0;j<THREADS;j++)sum+=gs[j*n*10+i];
        grad[i]=sum/(W*H*3);
    }
    return (float)(loss/(W*H*3));
}
