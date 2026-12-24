#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define W 848
#define H 480
#define N (W*H)
static unsigned char raw[N*3/2],out[N*3/2];
static float limit(float v,float a,float b){return fmaxf(a,fminf(b,v));}
int main(int argc,char **argv){
 if(argc!=2)return 1;
 float strength=atof(argv[1]);
 if(!isfinite(strength)||strength<0||strength>1)return 2;
 float map[256];
 int x[]={0,16,31,42,52,64,85,120,165,210,235,255};
 int y[]={0,16,18,29,44,61,90,132,177,215,235,255};
 for(int j=0;j<11;j++)for(int i=x[j];i<x[j+1];i++){
  float val=y[j]+(float)(i-x[j])*(y[j+1]-y[j])/(x[j+1]-x[j]);
  map[i]=i+strength*(val-i);
 }
 map[255]=255;
 size_t count;
 while((count=fread(raw,1,sizeof raw,stdin))==sizeof raw){
  for(int i=0;i<N;i++){
   float v=raw[i],d=0;
   if(i>=W*5&&i<N-W*5&&i%W>=5&&i%W<W-5){
    float fine=v-(raw[i-1]+raw[i+1]+raw[i-W]+raw[i+W])*.25f;
    float mid=v-(raw[i-2]+raw[i+2]+raw[i-2*W]+raw[i+2*W]+raw[i-2*W-2]+raw[i-2*W+2]+raw[i+2*W-2]+raw[i+2*W+2])*.125f;
    float wide=v-(raw[i-5]+raw[i+5]+raw[i-5*W]+raw[i+5*W])*.25f;
    d=limit(.72f*fine+.38f*mid+.13f*wide,-5,10)*limit((fabsf(mid)+fabsf(fine)-.7f)/5,0,1);
   }
   out[i]=(unsigned char)(.5f+limit(map[raw[i]]+strength*d,16,235));
  }
  for(int i=0;i<N/4;i++){
   int k=i/(W/2)*W*2+2*(i%(W/2));
   float l=raw[k],a=raw[N+i]-128,b=raw[N+N/4+i]-128;
   float sat=1+strength*(.14f*limit((l-37)/36,0,1)*limit((110-fmaxf(fabsf(a),fabsf(b)))/65,0,1)-.23f*limit((52-l)/18,0,1));
   out[N+i]=limit(128.5f+a*sat,16,240);
   out[N+N/4+i]=limit(128.5f+b*sat,16,240);
  }
  if(fwrite(out,1,sizeof out,stdout)!=sizeof out)return 2;
 }
 return count!=0 || ferror(stdin) || fflush(stdout)!=0;
}
