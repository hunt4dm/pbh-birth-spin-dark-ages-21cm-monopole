/* Independent massless scalar radial Teukolsky calculation, G=M=c=1.
   Y=R exp(i integral K/Delta dr), P=dY/dr. */
#include <math.h>
#include <complex.h>
typedef struct {double complex y,p;} field;
static inline field add(field y,field k,double h){return (field){y.y+h*k.y,y.p+h*k.p};}
static field rhs(double u,field y,double rp,double gap,double a,double w,int m,double lam){
    double d=gap*exp(u), r=rp+d, K=(r*r+a*a)*w-a*m;
    return (field){d*y.p,((2*I*K-gap-2*d)*y.p+(lam+2*I*w*r)*y.y)/(d+gap)};
}
double scalar_occupation(double a,double w,int m,double A,double maxdu,double re,double phase){
    double gap=2*sqrt(1-a*a),rp=1+gap/2,Kp=2*rp*w-a*m;
    double lam=A+a*a*w*w-2*a*m*w;
    double d0=gap*1e-7,u=log(d0/gap);
    double complex p0=(lam+2*I*w*rp)/(gap-2*I*Kp);
    field y={1+d0*p0,p0};
    while(u<log((re-rp)/gap)-1e-13){
        double d=gap*exp(u), r=rp+d, K=(r*r+a*a)*w-a*m;
        double h=fmin(log((re-rp)/gap)-u,fmin(maxdu,phase*(d+gap)/(1+2*fabs(K))));
        field k1=rhs(u,y,rp,gap,a,w,m,lam);
        field k2=rhs(u+h/2,add(y,k1,h/2),rp,gap,a,w,m,lam);
        field k3=rhs(u+h/2,add(y,k2,h/2),rp,gap,a,w,m,lam);
        field k4=rhs(u+h,add(y,k3,h),rp,gap,a,w,m,lam);
        y.y+=h/6*(k1.y+2*k2.y+2*k3.y+k4.y);
        y.p+=h/6*(k1.p+2*k2.p+2*k3.p+k4.p);
        u+=h;
    }
    double D=re*re-2*re+a*a,Amet=re*re+a*a;
    double complex inc=.5*((2-a*m/(Amet*w))*re*y.y+I*D/(Amet*w)*(y.y+re*y.p));
    double k=w-a*m/(2*rp),temp=gap/(8*M_PI*rp),b=k/temp;
    return 2*rp/w/(cabs(inc)*cabs(inc))*(fabs(b)>1e-8?k/expm1(b):temp*(1-.5*b));
}
