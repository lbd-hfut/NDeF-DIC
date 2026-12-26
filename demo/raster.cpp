// Pinhole projection in mm. All inputs are contiguous arrays owned by Python.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
struct V { double x,y,z; };
struct Tri { int a,b,c; };
struct Cam { double r[9], t[3], f, cx, cy; };
static V project(const V& p, const Cam& c) {
    auto axis=[&](int i){return c.r[3*i]*p.x+c.r[3*i+1]*p.y+c.r[3*i+2]*p.z+c.t[i];};
    double iz=1.0/axis(2);
    return {axis(0)*c.f*iz+c.cx,axis(1)*c.f*iz+c.cy,iz};
}
static uint32_t mix32(uint32_t a){
    a ^= a>>16; a *= 0x7feb352du; a ^= a>>15; a *= 0x846ca68bu;
    return a^(a>>16);
}
// Ink inclusions in the undeformed material volume. No UV cuts or camera-specific dots.
static float paint(double x,double y,double z,uint32_t seed){
    constexpr double pitch=.70;
    x/=pitch; y/=pitch; z/=pitch;
    int i=(int)floor(x), j=(int)floor(y), k=(int)floor(z);
    x-=i; y-=j; z-=k;
    double value=0;
    for(int a=0;a<2;++a) for(int b=0;b<2;++b) for(int c=0;c<2;++c){
        uint32_t h=mix32(seed ^ ((i+a)*73856093u) ^ ((j+b)*19349663u) ^ ((k+c)*83492791u));
        double dx=x-a-((h&255)-127.5)*.0029;
        double dy=y-b-(((h>>8)&255)-127.5)*.0029;
        double dz=z-c-(((h>>16)&255)-127.5)*.0029;
        double r=.28+(h>>24)*.00118;
        // Largest radius + jitter + transition band < 1 lattice spacing.
        double dark=(r*r-dx*dx-dy*dy-dz*dz)*12+.5;
        value=max(value,dark);
    }
    return float(224-199*min(1.,value));
}
#ifdef _WIN32
#define NDEF_EXPORT __declspec(dllexport)
#else
#define NDEF_EXPORT
#endif
extern "C" NDEF_EXPORT void render(
    int w,int h,int ss,int nv,int nt,int nq,uint32_t seed,
    const V* world,const V* material,const Tri* faces,const V* probes,const Cam* cam,
    float* image,float* depth,unsigned char* visible,int* face_id){
    const int sw=w*ss,sh=h*ss;
    const double shift=(ss-1)*.5;
    vector<V> vert(nv),query(nq);
    vector<int> head(w*h,-1),next(nq,-1);
    vector<float> zbuf(sw*sh,0);
    vector<int> owner(sw*sh,-1);
    for(int i=0;i<nv;i++) vert[i]=project(world[i],*cam);
    for(int i=0;i<nq;i++){
        auto p=query[i]=project(probes[i],*cam);
        int x=int(floor(p.x+.5)),y=int(floor(p.y+.5));
        if(x<0||x>=w||y<0||y>=h) continue;
        int id=y*w+x;next[i]=head[id];head[id]=i;visible[i]=1;
    }
    // Centre rays for depth and exact subpixel rays for the visibility probes.
    for(int f=0;f<nt;f++){
        auto t=faces[f]; V a=vert[t.a],b=vert[t.b],c=vert[t.c];
        double det=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
        if(abs(det)<1e-13) continue;
        double ux=(c.y-a.y)/det,uy=(a.x-c.x)/det,vx=(a.y-b.y)/det,vy=(b.x-a.x)/det;
        auto hit=[&](double x,double y){
            x-=a.x; y-=a.y;
            double u=x*ux+y*uy,v=x*vx+y*vy;
            if(u<-1e-9||v<-1e-9||u+v>1+1e-9) return 0.;
            return a.z+u*(b.z-a.z)+v*(c.z-a.z);
        };
        int x0=max(0,int(floor(min({a.x,b.x,c.x})+.5))),x1=min(w-1,int(floor(max({a.x,b.x,c.x})+.5)));
        int y0=max(0,int(floor(min({a.y,b.y,c.y})+.5))),y1=min(h-1,int(floor(max({a.y,b.y,c.y})+.5)));
        for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
            int id=y*w+x;
            for(int j=head[id];j>=0;j=next[j]){
                auto p=query[j];
                if(visible[j] && hit(p.x,p.y)>p.z+1e-11) visible[j]=0;
            }
            double iz=hit(x,y);
            if(iz>0 && (depth[id]==0||1./iz<depth[id])){
                depth[id]=float(1./iz); face_id[id]=f;
            }
            for(int sy=0;sy<ss;sy++) for(int sx=0;sx<ss;sx++){
                int q=(y*ss+sy)*sw+x*ss+sx;
                float z=float(hit(x+(sx-shift)/ss,y+(sy-shift)/ss));
                if(z>zbuf[q]){zbuf[q]=z;owner[q]=f;}
            }
        }
    }
    for(int y=0;y<sh;y++)for(int x=0;x<sw;x++){
        int f=owner[y*sw+x];
        if(f<0)continue;
        auto t=faces[f]; V a=vert[t.a],b=vert[t.b],c=vert[t.c];
        double dx=(x-shift)/ss-a.x,dy=(y-shift)/ss-a.y;
        double det=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
        double u=(dx*(c.y-a.y)-dy*(c.x-a.x))/det;
        double v=(dy*(b.x-a.x)-dx*(b.y-a.y))/det;
        double r=(1-u-v)*a.z,s=u*b.z,l=v*c.z;
        double scale=1./(r+s+l);
        V A=material[t.a],B=material[t.b],C=material[t.c];
        image[(y/ss)*w+x/ss]+=paint((r*A.x+s*B.x+l*C.x)*scale,
            (r*A.y+s*B.y+l*C.y)*scale,(r*A.z+s*B.z+l*C.z)*scale,seed)/(ss*ss);
    }
}
