// Three- or seven-frame, luma-only motion restoration. Inputs are planar 8-bit YUV420.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

typedef unsigned char Pixel;
typedef struct { int x, y; float error, quality; } Match;
static int w,h;
static float bound(float x,float a,float b){return fminf(b,fmaxf(a,x));}
static float unit(float x){return bound(x,0,1);}

// Compare 5x5 sparse samples in a 17-pixel support.
static float sad(const Pixel *a,const Pixel *b,int x,int y,int dx,int dy){
    if(x+dx<8 || y+dy<8 || x+dx>=w-8 || y+dy>=h-8) return 1000;
    int total=0;
    for(int j=-8;j<=8;j+=4){
        int k=(y+j)*w+x;
        for(int i=-8;i<=8;i+=4) total+=abs(a[k+i]-b[k+i+dy*w+dx]);
    }
    return total*.04f;
}

typedef struct {float x,y; int line;} Normal;

static Normal direction(const Pixel *cur,int x,int y){
    float xx=0,xy=0,yy=0;
    for(int j=-7;j<=7;j+=2) for(int i=-7;i<=7;i+=2){
        int p=(y+j)*w+x+i;
        float gx=cur[p+1]-cur[p-1],gy=cur[p+w]-cur[p-w];
        xx+=gx*gx; xy+=gx*gy; yy+=gy*gy;
    }
    float trace=xx+yy, gap=hypotf(xx-yy,2*xy);
    if(trace<200) return (Normal){0,0,-1};
    float angle=.5f*atan2f(2*xy,xx-yy);
    return (Normal){cosf(angle),sinf(angle),gap>.81818f*trace};
}

static Match search(const Pixel *a,const Pixel *b,int x,int y,Normal normal){
    float zero=sad(a,b,x,y,0,0);
    Match best={0,0,zero,0};
    if(zero<1) return best;
    float second=1000;
    for(int step=6;step;step/=2){
        int cx=best.x,cy=best.y,r=step==6?30:step*2;
        for(int j=cy-r;j<=cy+r;j+=step)
            for(int i=cx-r;i<=cx+r;i+=step){
                if(i==cx && j==cy) continue;
                float e=sad(a,b,x,y,i,j);
                if(e<best.error || (e==best.error && i*i+j*j<best.x*best.x+best.y*best.y)){
                    if(step==6) second=best.error;
                    best=(Match){i,j,e,0};
                }else if(step==6 && e<second) second=e;
            }
    }
    // On a straight edge, tangential motion is unobservable.
    if(normal.line){
        float d=best.x*normal.x+best.y*normal.y;
        best.x=(int)roundf(d*normal.x);
        best.y=(int)roundf(d*normal.y);
        best.error=sad(a,b,x,y,best.x,best.y);
        second=1000;
    }
    int dx=(int)roundf(4*normal.x),dy=(int)roundf(4*normal.y);
    float other=fminf(sad(a,b,x,y,best.x+dx,best.y+dy),
                      sad(a,b,x,y,best.x-dx,best.y-dy));
    if(!normal.line){
        other=fminf(other,sad(a,b,x,y,best.x-dy,best.y+dx));
        other=fminf(other,sad(a,b,x,y,best.x+dy,best.y-dx));
    }
    float gap=fminf(second,other)-best.error;
    best.quality=unit(gap/(.45f+.10f*best.error))*unit(1.6f-best.error/16)
                 *unit((zero-best.error)/(.25f*zero+1));
    return best;
}

// Fit the minimum of three matching costs, bounded to half a pixel.
static float offset(float a,float b,float c){
    float curvature=a+c-2*b;
    if(b<.05f || curvature<.05f || a>=1000 || c>=1000) return 0;
    return bound(.5f*(a-c)/curvature,-.5f,.5f);
}

typedef struct {int shift; float fx,fy,q;} Alignment;

static Alignment align_patch(const Pixel *cur,const Pixel *ref,int x,int y,Match m){
    Alignment none={0,0,0,0};
    if(m.error>=17) return none;
    int u=x+m.x,v=y+m.y;
    // Independent reverse match. A failed round trip indicates occlusion.
    Normal normal=direction(ref,u,v);
    if(normal.line<0) return none;
    Match r=search(ref,cur,u,v,normal);
    float back=hypotf(m.x+r.x,m.y+r.y);
    if(back>=2.5f || r.error>=17) return none;
    float fx=offset(sad(cur,ref,x,y,m.x-1,m.y),m.error,sad(cur,ref,x,y,m.x+1,m.y));
    float fy=offset(sad(cur,ref,x,y,m.x,m.y-1),m.error,sad(cur,ref,x,y,m.x,m.y+1));
    float q=unit(1.3f-fmaxf(m.error,r.error)/14)*unit(1-back/2.5f);
    return (Alignment){m.x+m.y*w,fx,fy,q};
}

static float sample(const Pixel *a,int p,Alignment t){
    int dx=t.fx<0?-1:1,dy=t.fy<0?-w:w;
    float u=fabsf(t.fx),v=fabsf(t.fy);
    p+=t.shift;
    return (a[p]*(1-u)+a[p+dx]*u)*(1-v)+(a[p+dy]*(1-u)+a[p+dy+dx]*u)*v;
}

// Transfer only additional high frequencies with matching polarity.
// Do not copy low-frequency brightness or color from a neighbor.
static float detail(const Pixel *cur,const Pixel *ref,int p,Alignment t,float *confidence){
    *confidence=0;
    if(t.q<=0) return 0;
    float c=cur[p],n=sample(ref,p,t);
    float l=cur[p-2],r=cur[p+2],a=cur[p-2*w],b=cur[p+2*w];
    float gx=r-l,gy=b-a;
    float energy=gx*gx+gy*gy;
    if(energy<9 || fabsf(c-n)>12+.52f*sqrtf(energy)) return 0;
    float L=sample(ref,p-2,t),R=sample(ref,p+2,t);
    float A=sample(ref,p-2*w,t),B=sample(ref,p+2*w,t);
    float dot=gx*(R-L)+gy*(B-A);
    float neighbor_energy=(R-L)*(R-L)+(B-A)*(B-A);
    if(dot<.75f*energy || dot*dot<.64f*energy*neighbor_energy) return 0;
    float h=c-(l+r+a+b)*.25f,hn=n-(L+R+A+B)*.25f;
    if(h*hn<0 || fabsf(hn)<=fabsf(h)+.6f) return 0;
    float diff=fabsf((l+r+a+b)-(L+R+A+B))*.25f;
    float excess=fabsf(hn)-fabsf(h),tol=6+.22f*sqrtf(energy);
    *confidence=t.q*unit(1.3f-diff/tol)*unit(excess/3)*unit(2-excess/tol);
    float lo=fminf(c,fminf(fminf(l,r),fminf(a,b)));
    float hi=fmaxf(c,fmaxf(fmaxf(l,r),fmaxf(a,b)));
    return bound(1.25f*(hn-h),fmaxf(-22,lo-c-2),fminf(22,hi-c+2));
}

// Refine a predicted displacement. The search center can be well outside
// the one-frame search radius on fast pans.
static Match local_match(const Pixel *a,const Pixel *b,int x,int y,int dx,int dy){
    Match m={dx,dy,sad(a,b,x,y,dx,dy),0};
    for(int step=4;step;step/=2){
        int cx=m.x,cy=m.y;
        int radius=step==4?8:step;
        for(int j=cy-radius;j<=cy+radius;j+=step)
            for(int i=cx-radius;i<=cx+radius;i+=step){
                if(i==cx && j==cy) continue;
                float e=sad(a,b,x,y,i,j);
                if(e<m.error) m=(Match){i,j,e,0};
            }
    }
    return m;
}

typedef struct { const Pixel *ref; Match m; Alignment t; } Candidate;

static Candidate distant(const Pixel *cur,const Pixel *ref,int x,int y,
                         Match seed,int distance){
    Candidate c={0};
    Match m=local_match(cur,ref,x,y,seed.x*distance,seed.y*distance);
    if(m.error>=15) return c;
    int u=x+m.x,v=y+m.y;
    // Start reverse refinement from the independent velocity prediction.
    Match rev=local_match(ref,cur,u,v,-seed.x*distance,-seed.y*distance);
    float back=hypotf(rev.x+m.x,rev.y+m.y);
    if(back>=2.5f || rev.error>=15) return c;
    float fx=offset(sad(cur,ref,x,y,m.x-1,m.y),m.error,sad(cur,ref,x,y,m.x+1,m.y));
    float fy=offset(sad(cur,ref,x,y,m.x,m.y-1),m.error,sad(cur,ref,x,y,m.x,m.y+1));
    float q=unit(1.25f-fmaxf(m.error,rev.error)/13)*unit(1-back/2.5f);
    c=(Candidate){ref,m,{m.x+m.y*w,fx,fy,q*(distance==2?.94f:.85f)}};
    return c;
}

static void transfer(const Pixel *prev,const Pixel *cur,const Pixel *next,
                     int x,int y,Match a,Match b,float *acc,float strength,
                     const Pixel **window,float *far){
    Candidate candidates[4];
    int count=0;
    for(int d=2;d<=3;d++) for(int side=-1;side<=1;side+=2){
        const Pixel *ref=window[3+side*d];
        if(!ref) continue;
        Candidate c=distant(cur,ref,x,y,side<0?a:b,d);
        if(c.t.q>.03f) candidates[count++]=c;
    }
    Alignment t=align_patch(cur,prev,x,y,a),s=align_patch(cur,next,x,y,b);
    if(!count && t.q==0 && s.q==0) return;
    for(int j=-15;j<=15;j++) for(int i=-15;i<=15;i++){
        int u=x+i,v=y+j;
        if(u<3||v<3||u>=w-3||v>=h-3) continue;
        int p=v*w+u;
        float qa=0,qb=0,da=0,db=0;
        if(u+a.x>=3&&u+a.x<w-3&&v+a.y>=3&&v+a.y<h-3)
            da=detail(cur,prev,p,t,&qa);
        if(u+b.x>=3&&u+b.x<w-3&&v+b.y>=3&&v+b.y<h-3)
            db=detail(cur,next,p,s,&qb);
        float weight=strength*(16-abs(i))*(16-abs(j))/256.f;
        float base=qa+qb<.001f?0:fmaxf(qa,qb)*((qa*da+qb*db)/(qa+qb));
        acc[p]+=weight*base;
        float best=base;
        for(int k=0;k<count;k++){
            Candidate *c=&candidates[k];
            int rx=u+c->m.x,ry=v+c->m.y;
            if(rx<3||ry<3||rx>=w-3||ry>=h-3) continue;
            float q;
            float value=detail(cur,c->ref,p,c->t,&q);
            if(q==0 || value*base<0) continue;
            // Reject locally misaligned texture even in a good block.
            float residual=sample(c->ref,p,c->t)-cur[p]-value/1.25f;
            float score=q*value/(1+residual*residual/48.f);
            if(fabsf(score)>fabsf(best)) best=score;
        }
        far[p]+=weight*bound(best-base,-8,8);
    }
}

static int cut(const Pixel *a,const Pixel *b){
    long long delta=0,bias=0,count=0;
    for(int y=1;y<h;y+=5) for(int x=1;x<w;x+=5){
        int d=a[y*w+x]-b[y*w+x];
        delta+=abs(d); bias+=d; count++;
    }
    return delta>29*count || llabs(bias)>19*count;
}

static void restore(const Pixel **window,
                    Pixel *out,float *sum,float strength,int frame){
    const Pixel *prev=window[2],*cur=window[3],*next=window[4];
    memcpy(out,cur,(size_t)w*h*3/2);
    float *extra=sum+w*h,*far=extra+w*h;
    memset(sum,0,3*(size_t)w*h*sizeof(float));
    // Bilinear overlap of block corrections. Transfer and directional correction are measured separately.
    for(int y=8;y<h-8;y+=16) for(int x=8;x<w-8;x+=16){
        Normal normal=direction(cur,x,y);
        if(normal.line<0) continue;
        Match a=search(cur,prev,x,y,normal),b=search(cur,next,x,y,normal);
        transfer(prev,cur,next,x,y,a,b,extra,strength,window,far);
        float vx=(b.x-a.x)*.5f,vy=(b.y-a.y)*.5f;
        float speed=hypotf(vx,vy);
        float agree=unit(1-hypotf(a.x+b.x,a.y+b.y)/(3+.55f*speed));
        float k=2.15f*strength*agree*sqrtf(a.quality*b.quality)*unit((speed-1)/4);
        if(k<.025f) continue;
        float radius=bound(speed*.31f,1,6);
        int dx=(int)roundf(vx*radius/speed),dy=(int)roundf(vy*radius/speed);
        int d=dy*w+dx,half=(int)roundf(dy*.5f)*w+(int)roundf(dx*.5f);
        for(int j=-15;j<=15;j++) for(int i=-15;i<=15;i++){
            int u=x+i,v=y+j;
            if(u<6||u>=w-6||v<6||v>=h-6) continue;
            int p=v*w+u;
            float l=cur[p-d],r=cur[p+d],c=cur[p];
            float left=cur[p-half],right=cur[p+half];
            float residual=c-(l+2*left+2*c+2*right+r)*.125f;
            float span=fabsf(l-r);
            float soft=unit((fminf(fabsf(l-c),fabsf(r-c))+.5f)/(span*.12f+1));
            float gain=unit((span-2)/12)*(.25f+.75f*soft);
            float change=bound(k*gain*residual,-18,18);
            float limit=bound(c+change,fminf(c,fminf(l,r))-2,fmaxf(c,fmaxf(l,r))+2);
            sum[p]+=(limit-c)*(16-abs(i))*(16-abs(j))/256.f;
        }
    }
    int changed=0,borrowed=0,distant_pixels=0;
    for(int p=0;p<w*h;p++){
        distant_pixels+=fabsf(far[p])>=.5f;
        extra[p]+=far[p];
        if(fabsf(extra[p])>=.5f) borrowed++;
        sum[p]=bound(sum[p]+extra[p],-25,25);
        if(fabsf(sum[p])<.5f) continue;
        out[p]=(Pixel)(bound(cur[p]+sum[p],0,255)+.5f);
        changed+=out[p]!=cur[p];
    }
    if(getenv("CF_STATS")) fprintf(stderr,"%d %d %d %d\n",frame,changed,borrowed,distant_pixels);
}

static int read_frame(Pixel *p,size_t n){
    size_t got=fread(p,1,n,stdin);
    if(got==n) return 1;
    if(!got && feof(stdin) && !ferror(stdin)) return 0;
    return -1;
}

int main(int argc,char **argv){
    if(argc!=4 && argc!=5) return 2;
    if(argc==5 && strcmp(argv[4],"3") && strcmp(argv[4],"7")) return 2;
    int radius=argc==5 && !strcmp(argv[4],"3")?1:3;
    int args[3];
    for(int i=0;i<3;i++){
        char *end;
        long v=strtol(argv[i+1],&end,10);
        if(end==argv[i+1] || *end || v<0 || v>8192 ||
           (i<2 && (v<18||v%2)) || (i==2 && v>100)) return 2;
        args[i]=(int)v;
    }
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    w=args[0]; h=args[1];
    size_t n=(size_t)w*h*3/2;
    Pixel *ring[7],*out=malloc(n);
    float *sum=malloc(3*(size_t)w*h*sizeof(float));
    if(!out||!sum) return 3;
    for(int i=0;i<7;i++) if(!(ring[i]=malloc(n))) return 3;
    int loaded=0,eof=0;
    for(int frame=0;;frame++){
        while(!eof && loaded<=frame+radius){
            int status=read_frame(ring[loaded%7],n);
            if(status<0) return 4;
            if(!status) eof=1;
            else loaded++;
        }
        if(frame>=loaded) break;
        const Pixel *window[7]={0};
        window[3]=ring[frame%7];
        for(int side=-1;side<=1;side+=2){
            for(int d=1;d<=radius;d++){
                int index=frame+side*d;
                if(index<0||index>=loaded) break;
                const Pixel *ref=ring[index%7];
                if(cut(window[3+side*(d-1)],ref)) break;
                window[3+side*d]=ref;
            }
        }
        const Pixel *result=window[3];
        if(window[2] && window[4]){
            restore(window,out,sum,args[2]*.01f,frame);
            result=out;
        }
        if(fwrite(result,1,n,stdout)!=n) return 5;
    }
    for(int i=0;i<7;i++) free(ring[i]);
    free(out);free(sum);
    return !loaded || fflush(stdout)!=0;
}
