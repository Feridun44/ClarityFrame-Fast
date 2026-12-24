// Fit local luma predictors from paired clean and degraded samples.
// No images are stored in the model, only regression coefficients.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
enum { K=25, B=9, P=4 };
typedef unsigned char U;
typedef struct { float coeff[B][P][K]; } Model;
static double gram[B][K][K+P];
static int counts[B];
static float clip(float v,float a,float b){return fminf(b,fmaxf(a,v));}

static int features(const U *p,int w,float *f,float *sigma,float *blend,int *other){
    int sum=0,k=0;
    float xx=0,yy=0,xy=0;
    for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
        int z=p[j*w+i];
        f[k++]=z; sum+=z;
    }
    float v=0;
    for(int i=0;i<K;i++){ f[i]-=sum/25.f; v+=f[i]*f[i]; }
    *sigma=sqrtf(v/25);
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        const U *q=p+j*w+i;
        float dx=q[1]-q[-1],dy=q[w]-q[-w];
        xx+=dx*dx; yy+=dy*dy; xy+=dx*dy;
    }
    float a=xx-yy,b=2*xy;
    if(a*a+b*b<.25f*(xx+yy)*(xx+yy)+1){
        *other=8; *blend=0; return 8;
    }
    float t=atan2f(b,a)*1.27323954f+8.f;
    int s=(int)t;
    *other=(s+1)%8; *blend=t-s; return s%8;
}

static void fit(int group,const float *f,float sigma,const U *p,int stride,int center){
    double scale=1./((sigma+4)*(sigma+4));
    counts[group]++;
    for(int i=0;i<K;i++){
        double u=f[i]*scale;
        for(int j=0;j<K;j++)gram[group][i][j]+=u*f[j];
        for(int r=0;r<P;r++)
            gram[group][i][K+r]+=u*(p[(r/2)*stride+r%2]-center);
    }
}

static int solve(Model *m){
    for(int g=0;g<B;g++){
        if(counts[g]<40)return 2;
        double (*a)[K+P]=gram[g];
        for(int i=0;i<K;i++)a[i][i]+=.001*counts[g];
        for(int i=0;i<K;i++){
            double d=a[i][i];
            for(int j=i;j<K+P;j++)a[i][j]/=d;
            for(int l=0;l<K;l++)if(i!=l){
                double u=a[l][i];
                for(int j=i;j<K+P;j++)a[l][j]-=u*a[i][j];
            }
        }
        for(int i=0;i<K;i++)for(int r=0;r<P;r++)
            m->coeff[g][r][i]=(float)a[i][K+r];
    }
    return 0;
}

// Catmull-Rom baseline at +/- a quarter of a source pixel.
static float cubic(const float *f,int dx,int dy){
    const float *p=f+12;
    float v=0;
    const float t[4]={-9,111,29,-3};
    for(int j=-1;j<=2;j++){
        const float *q=p+j*dy*5;
        v+=t[j+1]*(-9*q[-dx]+111*q[0]+29*q[dx]-3*q[2*dx]);
    }
    return v/16384.f-f[12];
}

// Smooth very small code-value fluctuations before predicting texture.
// The range gate rejects neighbors across a strong discontinuity.
static void clean(U *in,U *tmp,int w,int h){
    memcpy(tmp,in,w*h);
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int i=y*w+x;
        float correction=0;
        for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++){
            float d=tmp[i+j*w+k]-tmp[i];
            correction+=d*clip(1-fabsf(d)/10,0,1);
        }
        in[i]=(U)(tmp[i]+.5f+correction*.095f);
    }
}

static void run(const Model *m,const U *in,U *out,int w,int h,float amount){
    for(int y=0;y<h;y++) for(int x=0;x<w;x++){
        int idx=y*w+x;
        U *dst=out+4*y*w+2*x;
        if(y<2||x<2||x>=w-2||y>=h-2){
            dst[0]=dst[1]=dst[2*w]=dst[2*w+1]=in[idx];
            continue;
        }
        float f[K],sigma,t;
        int other,g=features(in+idx,w,f,&sigma,&t,&other);
        float gate=amount*clip((sigma-1.1f)/4,0,1);
        float limit=fminf(21,.85f*sigma+1);
        float lo=f[12],hi=lo;
        for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){
            float z=f[12+5*j+i];
            lo=fminf(lo,z);hi=fmaxf(hi,z);
        }
        for(int r=0;r<P;r++){
            float pred=0;
            for(int k=0;k<K;k++){
                float a=m->coeff[g][r][k],b=m->coeff[other][r][k];
                pred+=f[k]*(a+t*(b-a));
            }
            float base=cubic(f,2*(r%2)-1,2*(r/2)-1);
            float detail=clip(gate*(pred-base),-limit,limit);
            float v=in[idx]+clip(base+detail,lo-f[12]-2,hi-f[12]+2);
            dst[(r/2)*2*w+r%2]=(U)(clip(v,16,235)+.5f);
        }
    }
}

int main(int argc,char **argv){
    if(argc<4||argc>6)return 2;
    if(argc==6 && strcmp(argv[5],"clean"))return 2;
    int train=!strcmp(argv[1],"train");
    if(!train && strcmp(argv[1],"apply"))return 2;
    int w=atoi(argv[2]),h=atoi(argv[3]);
    if(w<6||h<6||w>4096||h>4096||w%2||h%2)return 2;
    int n=w*h,bytes=train?n:n*3/2;
    U *in=malloc(bytes),*out=malloc(6*n);
    if(!in||!out)return 3;
    Model m={0};
    if(!train && fread(&m,1,sizeof m,stdin)!=sizeof m)return 4;
    if(!train)for(int i=0;i<B;i++)for(int j=0;j<P;j++)for(int k=0;k<K;k++){
        float v=m.coeff[i][j][k];
        if(!isfinite(v)||fabsf(v)>100)return 4;
    }
    float amount=argc>=5?strtof(argv[4],0):1;
    if(!isfinite(amount)||amount<0||amount>3)return 2;
    size_t got;
    while((got=fread(in,1,bytes,stdin))){
        if(got!=(size_t)bytes)return 4;
        if(train){
            if(fread(out,1,4*n,stdin)!=(size_t)(4*n))return 4;
            for(int y=2;y<h-2;y++) for(int x=2;x<w-2;x++){
                float f[K],s,t;
                int other,g=features(in+y*w+x,w,f,&s,&t,&other);
                if(s>1)fit(t>.5f?other:g,f,s,out+4*w*y+2*x,2*w,in[y*w+x]);
            }
        }else{
            if(argc==6)clean(in,out,w,h);
            run(&m,in,out,w,h,amount);
            // Bilinear chroma upsampling at pixel centers.
            for(int c=0;c<2;c++)for(int y=0;y<h;y++)for(int x=0;x<w;x++){
                int i=x/2,j=y/2;
                int u=(int)clip(i+(x%2?1:-1),0,w/2-1);
                int v=(int)clip(j+(y%2?1:-1),0,h/2-1);
                U *a=in+n+c*n/4;
                out[4*n+c*n+y*w+x]=(9*a[j*w/2+i]+3*a[j*w/2+u]+3*a[v*w/2+i]+a[v*w/2+u]+8)/16;
            }
            if(fwrite(out,1,6*n,stdout)!=(size_t)(6*n))return 5;
        }
    }
    if(train && (solve(&m)||fwrite(&m,1,sizeof m,stdout)!=sizeof m))return 6;
    free(in);free(out);
    return ferror(stdin)||fflush(stdout)!=0;
}
