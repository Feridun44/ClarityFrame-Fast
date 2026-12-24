// Raw planar YUV420p in and out. No third-party image processing dependencies.
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

typedef unsigned char Byte;
typedef struct { int tap[4]; float w[4]; } Axis;

static float clamp(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

// Map output pixel centers to the centered 16:9 (or requested aspect) crop.
static Axis position(int i, int len, int out, float step) {
    float x = (i + .5f - out*.5f)*step + (len-1)*.5f;
    int base = (int)floorf(x);
    float t = x-base, u = 1-t;
    Axis a = {{0}, {-.5f*t*u*u, 1-t*t*(1+1.5f*u),
                    1-u*u*(1+1.5f*t), -.5f*u*t*t}};
    for (int k=0; k<4; k++) a.tap[k]=(int)clamp(base+k-1,0,len-1);
    return a;
}

static void plane(const Byte *in, Byte *out, int w, int h, int W, int H,
                  float strength, float *tmp, Axis *xs) {
    float step=fminf((float)w/W,(float)h/H);
    for(int x=0;x<W;x++) xs[x]=position(x,w,W,step);
    for(int y=0;y<h;y++) {
        const Byte *row=in+y*w;
        for(int x=0;x<W;x++) {
            Axis a=xs[x];
            float v=0;
            for(int k=0;k<4;k++) v+=row[a.tap[k]]*a.w[k];
            tmp[y*W+x]=v;
        }
    }
    // Adjacent output pixels reuse the same 4x4 source neighborhood.
    int previous_y=-1;
    Byte minima[8192], maxima[8192];
    for(int y=0;y<H;y++) {
        Axis b=position(y,h,H,step);
        if(previous_y!=b.tap[1]) {
            previous_y=b.tap[1];
            for(int i=0;i<w;i++) {
                int low=255, high=0;
                for(int j=0;j<4;j++) {
                    const Byte *row=in+b.tap[j]*w;
                    for(int k=(i>0?i-1:0);k<=i+2 && k<w;k++) {
                        if(row[k]<low) low=row[k];
                        if(row[k]>high) high=row[k];
                    }
                }
                minima[i]=(Byte)low;
                maxima[i]=(Byte)high;
            }
        }
        for(int x=0;x<W;x++) {
            Axis a=xs[x];
            float v=0;
            for(int k=0;k<4;k++) v+=tmp[b.tap[k]*W+x]*b.w[k];
            // Use only the four enclosing samples as the permitted brightness range.
            int top=b.tap[1]*w, bottom=b.tap[2]*w;
            float p=in[top+a.tap[1]], q=in[top+a.tap[2]];
            float r=in[bottom+a.tap[1]], s=in[bottom+a.tap[2]];
            float lo=fminf(fminf(p,q),fminf(r,s)), hi=fmaxf(fmaxf(p,q),fmaxf(r,s));
            float range=hi-lo;
            if(range>3) {
                // Steepen transitions primarily along coherent edges, leaving grain alone.
                float dx=fabsf(p+r-q-s), dy=fabsf(p+q-r-s);
                float coherence=clamp((dx+dy)/(2*range),0,1);
                float gain=strength*coherence*clamp((range-3)/20,0,1);
                // Estimate both sides of a soft edge beyond the enclosing cell.
                float low=minima[a.tap[1]], high=maxima[a.tap[1]];
                float span=high-low;
                gain*=clamp(1.6f*range/span,0,1);
                float z=clamp((v-low)/span,0,1);
                v+=span*fminf(1.0f,1.2f*gain)*z*(1-z)*(2*z-1);
            }
            out[y*W+x]=(Byte)(clamp(v,lo,hi)+.5f);
        }
    }
}

// Bounded back-projection for soft source edges before magnification.
// Estimate a mild optical blur with a separable five-tap binomial kernel.
static void refine(Byte *in, int w, int h, float amount, Byte *est, float *rows) {
    memcpy(est,in,(size_t)w*h);
    for(int pass=0;pass<2;pass++) {
        for(int y=0;y<h;y++) for(int x=2;x<w-2;x++) {
            int i=y*w+x;
            rows[i]=(est[i-2]+4*est[i-1]+6*est[i]+4*est[i+1]+est[i+2])/16.f;
        }
        for(int y=2;y<h-2;y++) for(int x=2;x<w-2;x++) {
            int i=y*w+x;
            float blurred=(rows[i-2*w]+4*rows[i-w]+6*rows[i]+4*rows[i+w]+rows[i+2*w])/16;
            float l=in[i-2],r=in[i+2],t=in[i-2*w],b=in[i+2*w],v=in[i];
            float contrast=fabsf(l-r)+fabsf(t-b);
            float gate=clamp((contrast-4)/18,0,1);
            float lo=fminf(v,fminf(fminf(l,r),fminf(t,b)));
            float hi=fmaxf(v,fmaxf(fmaxf(l,r),fmaxf(t,b)));
            float correction=est[i]-v+amount*gate*(v-blurred);
            est[i]=(Byte)(.5f+clamp(v+clamp(correction,-14,14),
                                    fmaxf(0,lo-1),fminf(255,hi+1)));
        }
    }
    // Smooth only the correction, not the original pixels.
    for(int i=0;i<w*h;i++) rows[i]=est[i]-in[i];
    for(int y=1;y<h-1;y++) for(int x=1;x<w-1;x++){
        int i=y*w+x;
        float d=.46f*rows[i]+.105f*(rows[i-1]+rows[i+1]+rows[i-w]+rows[i+w])
                +.03f*(rows[i-w-1]+rows[i-w+1]+rows[i+w-1]+rows[i+w+1]);
        in[i]=(Byte)(clamp(in[i]+d,0,255)+.5f);
    }
}

int main(int argc,char **argv) {
    if(argc!=6 && !(argc==7 && !strcmp(argv[6],"display"))) return 2;
    int d[5];
    for(int i=0;i<5;i++) {
        char *end;
        long n=strtol(argv[i+1],&end,10);
        if(end==argv[i+1] || *end || n<0 || n>8192 ||
           (i<4 && (n<2 || n%2)) || (i==4 && n>100)) return 2;
        d[i]=(int)n;
    }
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    int w=d[0],h=d[1],W=d[2],H=d[3];
    size_t n=w*h,m=W*H;
    Byte *in=malloc(n*3/2), *out=malloc(m*3/2>n?m*3/2:n);
    float *tmp=malloc(sizeof(float)*(W>w?W:w)*h);
    Axis *xs=malloc(sizeof(Axis)*W);
    if(!in || !out || !tmp || !xs) return 3;
    size_t count;
    while((count=fread(in,1,n*3/2,stdin))) {
        if(count!=n*3/2) return 4;
        if(argc==7) refine(in,w,h,d[4]*.0075f,out,tmp);
        plane(in,out,w,h,W,H,d[4]*.01f,tmp,xs);
        for(int c=0;c<2;c++)
            plane(in+n+c*n/4,out+m+c*m/4,w/2,h/2,W/2,H/2,d[4]*.004f,tmp,xs);
        if(fwrite(out,1,m*3/2,stdout)!=m*3/2) return 5;
    }
    free(in); free(out); free(tmp); free(xs);
    return ferror(stdin) || fflush(stdout)!=0;
}
