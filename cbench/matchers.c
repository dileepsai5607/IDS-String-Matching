/* cbench/matchers.c -- compiled (C, -O2) versions of the four matchers, all-matches
 * mode, identical semantics to matchers/*.py: a record is flagged if any signature
 * occurs as a substring. Usage:
 *   ./matchers <algo> <signatures.txt> <records.txt> <decisions_out|-> [repeat]
 * algo: kmp | rk | ac | bloom.  Signatures are one per line (already padded with
 * spaces by the caller if required). Prints: algo N records detected seconds rec_per_s build_ms
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}

typedef struct {char **s; int *len; int n;} strs;

static strs read_lines(const char *path){
  FILE *f=fopen(path,"rb"); if(!f){perror(path);exit(1);}
  fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
  char *buf=malloc(sz+1); if(fread(buf,1,sz,f)!=(size_t)sz){perror("read");exit(1);} buf[sz]=0; fclose(f);
  int cap=1024; strs r={malloc(cap*sizeof(char*)),malloc(cap*sizeof(int)),0};
  char *p=buf;
  while(p<buf+sz){ char *e=memchr(p,'\n',buf+sz-p); if(!e) e=buf+sz; *e=0;
    if(e>p){ if(r.n==cap){cap*=2;r.s=realloc(r.s,cap*sizeof(char*));r.len=realloc(r.len,cap*sizeof(int));}
      r.s[r.n]=p; r.len[r.n]=(int)(e-p); r.n++; }
    p=e+1; }
  return r;
}

/* ---------------- KMP ---------------- */
typedef struct {int **fail;} kmp_t;
static kmp_t kmp_build(strs *S){kmp_t k; k.fail=malloc(S->n*sizeof(int*));
  for(int i=0;i<S->n;i++){int m=S->len[i]; int *f=malloc(m*sizeof(int)); f[0]=0; int q=0;
    for(int j=1;j<m;j++){while(q>0&&S->s[i][j]!=S->s[i][q])q=f[q-1]; if(S->s[i][j]==S->s[i][q])q++; f[j]=q;} k.fail[i]=f;}
  return k;}
static int kmp_search(const char *t,int n,const char *p,int m,const int *f){int q=0;
  for(int i=0;i<n;i++){while(q>0&&t[i]!=p[q])q=f[q-1]; if(t[i]==p[q])q++; if(q==m) return 1;} return 0;}

/* ---------------- Rabin-Karp ---------------- */
#define RKB 256ULL
#define RKM 1000000007ULL
typedef struct {uint64_t *h,*pw;} rk_t;
static rk_t rk_build(strs *S){rk_t r; r.h=malloc(S->n*8); r.pw=malloc(S->n*8);
  for(int i=0;i<S->n;i++){uint64_t h=0,p=1; for(int j=0;j<S->len[i];j++){h=(h*RKB+(unsigned char)S->s[i][j])%RKM; if(j) p=(p*RKB)%RKM;} r.h[i]=h; r.pw[i]=p;}
  return r;}
static int rk_search(const char *t,int n,const char *p,int m,uint64_t hp,uint64_t pw){
  if(m>n) return 0; uint64_t h=0; for(int j=0;j<m;j++) h=(h*RKB+(unsigned char)t[j])%RKM;
  for(int i=0;;i++){ if(h==hp && memcmp(t+i,p,m)==0) return 1; if(i+m>=n) break;
    h=(h+RKM-((unsigned char)t[i]*pw)%RKM)%RKM; h=(h*RKB+(unsigned char)t[i+m])%RKM; }
  return 0;}

/* ---------------- Aho-Corasick (dense goto over 256 symbols) ---------------- */
typedef struct {int *go; int *fail; int *out; int ns;} ac_t;
static ac_t ac_build(strs *S){ int maxs=1; for(int i=0;i<S->n;i++) maxs+=S->len[i];
  ac_t a; a.go=malloc((size_t)maxs*256*sizeof(int)); memset(a.go,-1,(size_t)maxs*256*sizeof(int));
  a.fail=calloc(maxs,sizeof(int)); a.out=calloc(maxs,sizeof(int)); a.ns=1;
  for(int i=0;i<S->n;i++){int s=0; for(int j=0;j<S->len[i];j++){unsigned char c=S->s[i][j];
      if(a.go[s*256+c]<0) a.go[s*256+c]=a.ns++; s=a.go[s*256+c];} a.out[s]++; }
  int *q=malloc(a.ns*sizeof(int)); int h=0,tl=0;
  for(int c=0;c<256;c++){int t=a.go[c]; if(t<0) a.go[c]=0; else {a.fail[t]=0; q[tl++]=t;}}
  while(h<tl){int s=q[h++]; a.out[s]+=a.out[a.fail[s]];
    for(int c=0;c<256;c++){int t=a.go[s*256+c]; if(t<0) a.go[s*256+c]=a.go[a.fail[s]*256+c];
      else {a.fail[t]=a.go[a.fail[s]*256+c]; q[tl++]=t;}}}
  free(q); return a;}
static int ac_count(ac_t *a,const char *t,int n){int s=0,cnt=0; for(int i=0;i<n;i++){s=a->go[s*256+(unsigned char)t[i]]; cnt+=a->out[s];} return cnt;}

/* ---------------- Bloom (windowed, k independent hashes, exact verification) ---------------- */
static uint64_t fnv(const char *s,int m,uint64_t seed){uint64_t h=1469598103934665603ULL^(seed*0x9E3779B97F4A7C15ULL);
  for(int i=0;i<m;i++){h^=(unsigned char)s[i]; h*=1099511628211ULL;} h^=h>>33; h*=0xff51afd7ed558ccdULL; h^=h>>33; return h;}
typedef struct {uint8_t *bits; uint64_t M; int k; int *lens; int nl; strs *S;} bl_t;
static void bl_set(bl_t *b,const char *s,int m){for(int i=0;i<b->k;i++){uint64_t x=fnv(s,m,i)%b->M; b->bits[x>>3]|=1<<(x&7);}}
static int bl_has(bl_t *b,const char *s,int m){for(int i=0;i<b->k;i++){uint64_t x=fnv(s,m,i)%b->M; if(!(b->bits[x>>3]&(1<<(x&7)))) return 0;} return 1;}
static bl_t bl_build(strs *S){bl_t b; b.S=S; b.k=7; b.M = (uint64_t)(S->n*20>80000?S->n*20:80000);
  b.bits=calloc(b.M/8+1,1); b.lens=malloc(S->n*sizeof(int)); b.nl=0;
  for(int i=0;i<S->n;i++){bl_set(&b,S->s[i],S->len[i]); int f=0; for(int j=0;j<b.nl;j++) if(b.lens[j]==S->len[i]) f=1; if(!f) b.lens[b.nl++]=S->len[i];}
  return b;}
static int bl_match(bl_t *b,const char *t,int n){int hits=0;
  for(int li=0;li<b->nl;li++){int m=b->lens[li]; for(int i=0;i+m<=n;i++) if(bl_has(b,t+i,m)){
        for(int j=0;j<b->S->n;j++) if(b->S->len[j]==m && memcmp(b->S->s[j],t+i,m)==0){hits++; break;}}}
  return hits>0;}

int main(int argc,char **argv){
  if(argc<5){fprintf(stderr,"usage\n");return 1;}
  const char *algo=argv[1]; strs S=read_lines(argv[2]); strs T=read_lines(argv[3]); int rep=argc>5?atoi(argv[5]):1;
  double t0=now(); kmp_t K={0}; rk_t R={0}; ac_t A={0}; bl_t B={0};
  if(!strcmp(algo,"kmp")) K=kmp_build(&S); else if(!strcmp(algo,"rk")) R=rk_build(&S);
  else if(!strcmp(algo,"ac")) A=ac_build(&S); else B=bl_build(&S);
  double build=now()-t0;
  char *dec=malloc(T.n); long det=0; double t1=now();
  for(int r=0;r<rep;r++){ det=0;
    for(int i=0;i<T.n;i++){int d=0;
      if(!strcmp(algo,"kmp")){int c=0; for(int j=0;j<S.n;j++) c+=kmp_search(T.s[i],T.len[i],S.s[j],S.len[j],K.fail[j]); d=c>0;}
      else if(!strcmp(algo,"rk")){int c=0; for(int j=0;j<S.n;j++) c+=rk_search(T.s[i],T.len[i],S.s[j],S.len[j],R.h[j],R.pw[j]); d=c>0;}
      else if(!strcmp(algo,"ac")) d=ac_count(&A,T.s[i],T.len[i])>0;
      else d=bl_match(&B,T.s[i],T.len[i]);
      dec[i]=d?'1':'0'; det+=d; } }
  double el=(now()-t1)/rep;
  if(strcmp(argv[4],"-")){FILE *o=fopen(argv[4],"wb"); fwrite(dec,1,T.n,o); fclose(o);}
  printf("%s %d %d %ld %.6f %.1f %.3f\n",algo,S.n,T.n,det,el,T.n/el,build*1e3);
  return 0;}
