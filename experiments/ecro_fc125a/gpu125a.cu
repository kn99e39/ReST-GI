
extern "C" __global__ void apply_blocks(
    const float *coef, const unsigned char *select, const unsigned short *masks,
    const float *source, float *output, int n, int nt, int k, int smooth)
{
    // One thread owns one RGB output direction. All contributions are private.
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= n*64*3) return;
    int c=lane%3, out=lane/3%64, patch=lane/(64*3);
    int p=2*((out/16)%2)+(out%2);
    int i=8*(out/32)+(out%16)/2;
    float x=((p/2)*3+(p%2))*.25f;
    float bx0=(1.f-x)*(1.f-x), bx1=2.f*x*(1.f-x), bx2=x*x;
    float value=0.f;
    for (int j=0; j<16; ++j) {
        int b=i*16+j;
        int offset=(patch*256+b);
        const float *w=coef+(offset*3+c)*k;
        unsigned int bits=smooth?0:masks[b*nt+select[offset]];
        int i0=32*(j/8)+2*(j%8);
        float s0=source[(patch*64+i0)*3+c];
        float s1=source[(patch*64+i0+1)*3+c];
        float s2=source[(patch*64+i0+16)*3+c];
        float s3=source[(patch*64+i0+17)*3+c];
        float u0=s0+.75f*s1+.25f*s2;
        float u1=.25f*s1+.75f*s2+s3;
        float a=0.f;
        if (k==4) {
            const float sx[4]={s0,s1,s2,s3};
            #pragma unroll
            for (int h=0;h<4;++h) {
                float d=((h/2)*3+(h%2))*.25f;
                float t=(x+d)*.5f, l=1.f-t;
                a+=sx[h]*(w[0]*l*l+w[1]*2.f*l*t+w[2]*t*t);
            }
        } else {
            float left=bx0*w[0]+bx1*w[2]+bx2*w[4];
            float right=bx0*w[1]+bx1*w[3]+bx2*w[5];
            a=left*u0+right*u1;
        }
        unsigned int sel=(bits>>(p*4));
        float z=smooth?3.f*x*(1.f-x)*(s1+s2):
                  (((sel&1)?s0:0.f)+((sel&2)?s1:0.f)+((sel&4)?s2:0.f)+((sel&8)?s3:0.f));
        value+=fmaf(w[k-1],z,a);
    }
    output[lane]=value;
}
