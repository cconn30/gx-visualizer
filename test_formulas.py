import numpy as np
from scipy.integrate import solve_ivp

rng=np.random.default_rng(0)
def zfun(u,p,th,k):
    return np.exp(1j*th)*(u-1j*p) * np.exp(1j*k*p*u)

# Check 1: z(u) is a geodesic of g=(1+k r^2)^2 dr^2 + r^2 dθ^2.
# We pick a random geodesic z(u) determined by the pair (p, th) in Gx and curvature k(appa).
# Take the position and velocity of z(u) at some u0 and solve geodesic equations numerically as ODE.
# A geodesic is determined by starting position and velocity, so if z(u) is a geodesic, both curves will agree.
# We expect a small amount of error due to the resolution of the evaluation at discrete points.

def rhs(t,s,k):
    """Geodesic equations of g=(1+kr^2)^2 dr^2 + r^2 dtheta^2 in polar coordinates (r,θ) 
    with parameter t, written as a first order system for solve_ivp. 
    
    t represents time (only included to make solve_ivp work),
    s is the current state [r, theta, r', theta'],
    k is the curvature kappa.
    
    function returns the time derivate [r',theta',r'',theta'']."""
    r,th,dr,dth=s
    a=1+k*r*r # the metric is a^2 dr^2 + r^2 dtheta^2.
    ddr = -(2*k*r/a)*dr*dr + (r/a**2)*dth*dth # r'' = -(a'/a) r'^2 + (r/a^2) theta'^2 where a'=2kr.
    ddth = -2*dr*dth/r # theta'' = -2 r' theta'/r
    return [dr,dth,ddr,ddth]

def polar(u,p,th,k,h=1e-6):
    """Position and velocity of z(u) in polar coordinates.
    Returns (r,theta,r',theta') where r=|z(u)|, theta=arg(z(u)), r' = dr/du, theta' = dtheta/du.
    The derivatives are computed numerically using step size h."""
    z = zfun(u,p,th,k)
    z2 = zfun(u+h,p,th,k)
    z1 = zfun(u-h,p,th,k)
    r = abs(z)
    dr = (abs(z2)-abs(z1))/(2*h)
    dth = np.angle(z2/z1)/(2*h)
    return r,np.angle(z),dr,dth

err=0

for i in range(20):
    # random geodesic parameters on R=1
    k=rng.uniform(-0.9,4) # must be greater than -1/R^2=-1
    p=rng.uniform(-.8,.8)
    th=rng.uniform(-3,3)
    U=np.sqrt(1-p*p) # th geodesic is in the disk for |u| <= U; in generality replace 1^2=1 with R^2
    u0=0.3*U if abs(p)>.05 else 0.5 # starting point; if p approx 0, then u0 must be away from 0 to avoid singularity at r=0
    s0=polar(u0,p,th,k)
    # solve geodesic equations then convert to complex re^{i theta} for comparison with z(u)
    sol=solve_ivp(rhs,[0,0.5],s0,args=(k,),rtol=1e-10,atol=1e-12,dense_output=True)
    pts=sol.y[0]*np.exp(1j*sol.y[1])
    # Sample z(u) finely around the same stretch of the curve
    us=np.linspace(u0-0.6,u0+0.8,4000); zz=zfun(us,p,th,k) # resolution causes the error but good enough for comparison
    # the curves are traced at different speeds, so compare them as curves by finding the distance between each ODE point q and the nearst sample of z(u)
    err=max(err,max(np.min(abs(zz-q)) for q in pts))

print("max dist ODE geodesic vs closed form:",err)

# Check 2: the geodesic g_x(al) indeed passes through x. 
# For x=re^{iT}, we claim that the geodesic leaving x at angle al(pha) from the radial direction has the label
# p = r sin(al), th = T+al-kpu, where u = r cos(al), and it is at x when the parameter equals that u.
# Letting al vary over all angles gives the full curve G_x. 
# Method: pick random x, al, and k, and compute the label (p, th), and evaluate z(u) at u = r cos(al). We want the result to be x = r exp(iT).
# This holds since u - ip = re^{-i al} and th+kpu = T+al, so z(u) = re^{iT}. We again expect an error, but this time just due to rounding.

err=0

for i in range(200):
    k=rng.uniform(-0.9,4) # curvature parameter on R=1 (ie k>-1/R^2=-1)
    # random point x in the disk of radius 1
    r=rng.uniform(0.05,1)
    T=rng.uniform(-3,3)
    # random angle al(pha) for the geodesic leaving x
    al=rng.uniform(-3,3)
    # label (p,th) of the geodesic and the parameter u at which is hits x
    p=r*np.sin(al)
    u=r*np.cos(al)
    th=T+al-k*p*u
    # distance between z(u) and x = r exp(iT)
    err=max(err,abs(zfun(u,p,th,k)-r*np.exp(1j*T)))

print("max |z(u_x)-x| on G_x:",err)

# Check 3: geodesics leaving x refocus at the conjugate point y. 
# We claim that on the geodesic (p,th), the points at parameters ux and uy are conjugate exactly when k*ux*uy = -(1+k*p^2).
# So the conjugate partner of x is at uy = -(1+ k*p^2)/(k*ux).
# Method: rotate the geodesic at x by a small angle eps(ilon) and measure how far the rotated geodesic passes from y.
# if y is conjugate to x then the distance between the geodesic and y shrinks quadratically, and if not conjguate, then it shrinks linearly.

k=3 # k > 1 so conjugate pairs exist inside R=1
# label of the original geodesic
p=0.25
th=0
ux=0.75 # parameter of x
uy=-(1+k*p*p)/(k*ux) # parameter of y, conjugate to x

# for x = re^{iT}, we find the direction a0 of the geodesic at x.
# since p = r sin(a0) and ux = r cos(a0), a0 is the angle of (ux,p).
r=np.hypot(ux,p)
T=np.angle(zfun(ux,p,th,k))
a0=np.arctan2(p,ux)

def dist_at(eps):
    """Distance from the point z(u_target) on the original geodesic to the geodesic through x whose direction is rotated by eps."""
    # rotated angle and label of rotated geodesic via G_x formula from Check 2
    al=a0+eps
    p2=r*np.sin(al)
    th2=T+al-k*p2*r*np.cos(al)
    # sample rotated geodesic and take the closest sample
    y=zfun(uy,p,th,k)
    us=np.linspace(-1, 1, 200001) # so that spacing is 1e-5
    return np.min(abs(zfun(us,p2,th2,k)-y))

print("uy=",uy," miss distance for eps=1e-2,1e-3:",dist_at(1e-2),dist_at(1e-3),"(quadratic => conjugate)")
