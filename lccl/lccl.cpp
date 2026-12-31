#include "lccl.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <cerrno>
#include <cctype>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
namespace {
using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
constexpr size_t IO_CHUNK = 8 * 1024 * 1024;
struct Failure { lcclResult_t code; };
// System errors name the failing line and errno on stderr (like CUDA's error strings): "LCCL system error" alone
// cannot be debugged on a remote Mac (Mac 1 after a reboot, 2026-12-07).
#define require(...) require_at(__LINE__, __VA_ARGS__)
void require_at(int line, bool ok, lcclResult_t code=LCCL_INVALID_ARGUMENT) {
    if (ok) return;
    if (code==LCCL_SYSTEM_ERROR) { int e=errno; fprintf(stderr,"[lccl] system error at lccl.cpp:%d: errno %d (%s)\n",line,e,strerror(e)); }
    else if (getenv("LCCL_DEBUG")) fprintf(stderr,"[lccl] error %d at lccl.cpp:%d\n",int(code),line);
    throw Failure{code};
}
struct Socket {
    int fd=-1;
    Socket()=default;
    explicit Socket(int f):fd(f) {}
    Socket(Socket&& s) noexcept:fd(s.fd) { s.fd=-1; }
    Socket& operator=(Socket&& s) noexcept { if(this!=&s) { if(fd>=0) close(fd); fd=s.fd; s.fd=-1; } return *this; }
    Socket(const Socket&)=delete;
    ~Socket() { if(fd>=0) close(fd); }
};
int envint(const char* key,int fallback,int max) {
    const char* s=getenv(key); if(!s) return fallback;
    char* end; long v=strtol(s,&end,10);
    require(*s && !*end && v>0 && v<=max); return int(v);
}
void ready(int fd,short events,Deadline end) {
    for(;;) {
        auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(end-Clock::now()).count();
        require(ms>0,LCCL_TIMEOUT);
        pollfd p{fd,events,0}; int n=poll(&p,1,int(std::min<int64_t>(ms,1000)));
        if(n<0 && errno==EINTR) continue;
        require(n>=0,LCCL_SYSTEM_ERROR);
        if(n && (p.revents&events)) return;
        if(n && (p.revents&(POLLERR|POLLHUP|POLLNVAL))) throw Failure{LCCL_PEER_ERROR};
    }
}
Socket socket_new() {
    Socket s(::socket(AF_INET,SOCK_STREAM,0)); require(s.fd>=0,LCCL_SYSTEM_ERROR);
    require(fcntl(s.fd,F_SETFL,O_NONBLOCK)==0,LCCL_SYSTEM_ERROR);
    int one=1, buf=8*1024*1024;
    require(setsockopt(s.fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one))==0,LCCL_SYSTEM_ERROR);
    require(setsockopt(s.fd,SOL_SOCKET,SO_SNDBUF,&buf,sizeof(buf))==0,LCCL_SYSTEM_ERROR);
    require(setsockopt(s.fd,SOL_SOCKET,SO_RCVBUF,&buf,sizeof(buf))==0,LCCL_SYSTEM_ERROR);
#ifdef SO_NOSIGPIPE
    require(setsockopt(s.fd,SOL_SOCKET,SO_NOSIGPIPE,&one,sizeof(one))==0,LCCL_SYSTEM_ERROR);
#endif
    return s;
}
sockaddr_in address(const std::string& host,int port) {
    addrinfo hints{}, *out=nullptr; hints.ai_family=AF_INET; hints.ai_socktype=SOCK_STREAM;
    require(getaddrinfo(host.c_str(),nullptr,&hints,&out)==0);
    sockaddr_in a=*reinterpret_cast<sockaddr_in*>(out->ai_addr); freeaddrinfo(out);
    a.sin_port=htons(uint16_t(port)); return a;
}
Socket listen_on(int port) {
    auto s=socket_new(); int one=1; setsockopt(s.fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    auto a=address("0.0.0.0",port);
    require(bind(s.fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))==0,LCCL_SYSTEM_ERROR);
    require(listen(s.fd,512)==0,LCCL_SYSTEM_ERROR); return s;
}
Socket accept_one(int fd,Deadline end) {
    for(;;) {
        ready(fd,POLLIN,end); int f=accept(fd,nullptr,nullptr);
        if(f<0 && (errno==EAGAIN || errno==EINTR)) continue;
        require(f>=0,LCCL_SYSTEM_ERROR); Socket s(f);
        int one=1,buf=8*1024*1024;
        // A connection the peer already abandoned (a retried connect left in our accept queue) comes back reset:
        // setsockopt fails with EINVAL/ECONNRESET. Drop it and keep accepting instead of failing the whole init.
        if(fcntl(f,F_SETFL,O_NONBLOCK)!=0 ||
           setsockopt(f,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one))!=0 ||
           setsockopt(f,SOL_SOCKET,SO_SNDBUF,&buf,sizeof(buf))!=0 ||
           setsockopt(f,SOL_SOCKET,SO_RCVBUF,&buf,sizeof(buf))!=0) {
            if(getenv("LCCL_DEBUG")) fprintf(stderr,"[lccl] dropped a dead incoming connection (errno %d)\n",errno);
            continue;
        }
#ifdef SO_NOSIGPIPE
        setsockopt(f,SOL_SOCKET,SO_NOSIGPIPE,&one,sizeof(one));
#endif
        return s;
    }
}
Socket connect_to(const sockaddr_in& a,const sockaddr_in* local,Deadline end) {
    for(;;) {
        require(Clock::now()<end,LCCL_TIMEOUT); auto s=socket_new();
        if(local) require(bind(s.fd,reinterpret_cast<const sockaddr*>(local),sizeof(*local))==0,LCCL_SYSTEM_ERROR);
        int rc=connect(s.fd,reinterpret_cast<const sockaddr*>(&a),sizeof(a));
        if(rc==0) return s;
        if(errno==EINPROGRESS) {
            try { ready(s.fd,POLLOUT,end); } catch(const Failure& e) { if(e.code==LCCL_TIMEOUT) throw; }
            int error=0; socklen_t len=sizeof(error);
            if(getsockopt(s.fd,SOL_SOCKET,SO_ERROR,&error,&len)==0 && error==0) return s;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}
// Setup uses nonblocking duplex exchange; established sockets use blocking
// directional payload I/O. Refresh syscall timeouts against the collective deadline.
void exchange(int fd,const void* send,size_t ns,void* recv,size_t nr,Deadline end) {
    auto s=static_cast<const char*>(send); auto r=static_cast<char*>(recv);
    size_t so=0,ro=0;
    bool blocking=(fcntl(fd,F_GETFL,0)&O_NONBLOCK)==0;
    auto timeout=[&](int option) {
        auto us=std::chrono::duration_cast<std::chrono::microseconds>(end-Clock::now()).count();
        require(us>0,LCCL_TIMEOUT);
        timeval tv{};
        tv.tv_sec=static_cast<decltype(tv.tv_sec)>(us/1000000);
        tv.tv_usec=static_cast<decltype(tv.tv_usec)>(us%1000000);  // suseconds_t is int on macOS
        require(setsockopt(fd,SOL_SOCKET,option,&tv,sizeof(tv))==0,LCCL_SYSTEM_ERROR);
    };
    while(so<ns || ro<nr) {
        require(Clock::now()<end,LCCL_TIMEOUT);
        size_t before=so+ro;
        if(so<ns) {
#ifdef MSG_NOSIGNAL
            constexpr int flags=MSG_NOSIGNAL;
#else
            constexpr int flags=0;
#endif
            if(blocking) timeout(SO_SNDTIMEO);
            ssize_t n=::send(fd,s+so,std::min(IO_CHUNK,ns-so),flags);
            if(n>0) so+=size_t(n);
            else require(n<0 && (errno==EAGAIN || errno==EWOULDBLOCK || errno==EINTR),LCCL_PEER_ERROR);
        }
        if(ro<nr) {
            if(blocking) timeout(SO_RCVTIMEO);
            ssize_t n=::recv(fd,r+ro,std::min(IO_CHUNK,nr-ro),blocking?MSG_WAITALL:0);
            if(n>0) ro+=size_t(n);
            else require(n<0 && (errno==EAGAIN || errno==EWOULDBLOCK || errno==EINTR),LCCL_PEER_ERROR);
        }
        if(so+ro==before) ready(fd,short((so<ns?POLLOUT:0)|(ro<nr?POLLIN:0)),end);
    }
}
// Small dependency-free JSON reader. Preserve object keys; accept arrays for links too.
struct Json {
    std::string value; std::map<std::string,Json> children;
};
struct Parser {
    std::string s; size_t p=0;
    void ws() { while(p<s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p; }
    char take() { require(p<s.size()); return s[p++]; }
    std::string str() {
        require(take()=='"'); std::string v;
        for(;;) { char c=take(); if(c=='"') return v;
            require(static_cast<unsigned char>(c)>=32);
            if(c=='\\') { c=take(); require(c=='"'||c=='\\'||c=='/'); } v+=c; }
    }
    Json parse(int depth=0) {
        require(depth<32); ws(); require(p<s.size()); Json j;
        if(s[p]=='"') { j.value=str(); return j; }
        char c=take();
        if(c=='{' || c=='[') {
            char close=c=='{'?'}':']'; ws(); if(p<s.size() && s[p]==close) { ++p; return j; }
            for(size_t i=0;;++i) {
                ws(); std::string key=c=='{'?str():std::to_string(i); ws();
                if(c=='{') require(take()==':');
                require(j.children.emplace(key,parse(depth+1)).second); ws(); char sep=take();
                if(sep==close) return j;
                require(sep==',');
            }
        }
        j.value=c; while(p<s.size() && s[p]!=',' && s[p]!=']' && s[p]!='}' && !std::isspace(static_cast<unsigned char>(s[p]))) j.value+=take();
        require(j.value=="null" || j.value=="true" || j.value=="false" || j.value.find_first_not_of("0123456789.eE+-")==std::string::npos); return j;
    }
};
size_t width(lcclDataType_t dt) { require(dt>=LCCL_F32 && dt<=LCCL_BF16); return dt==LCCL_F32?4:2; }
float decode(const char* p,lcclDataType_t dt) {
    if(dt==LCCL_F32) { float f; memcpy(&f,p,4); return f; }
    uint16_t h; memcpy(&h,p,2); uint32_t b;
    if(dt==LCCL_BF16) b=uint32_t(h)<<16;
    else {
        uint32_t sign=uint32_t(h&0x8000)<<16, e=(h>>10)&31, m=h&1023;
        if(e==0) { if(!m) b=sign; else { int exp=-14; while(!(m&1024)) { m<<=1; --exp; } b=sign|uint32_t(exp+127)<<23|(m&1023)<<13; } }
        else b=sign|(e==31?255:e+112)<<23|m<<13;
    }
    float f; memcpy(&f,&b,4); return f;
}
uint32_t rounded(uint32_t v,unsigned shift) {
    uint32_t q=v>>shift, mask=(uint32_t(1)<<shift)-1, tail=v&mask, half=uint32_t(1)<<(shift-1);
    return q+(tail>half || (tail==half && (q&1)));
}
void encode(char* p,float f,lcclDataType_t dt) {
    if(dt==LCCL_F32) { memcpy(p,&f,4); return; }
    uint32_t b; memcpy(&b,&f,4); uint16_t h;
    if(dt==LCCL_BF16) {
        h=uint16_t((b+0x7fff+((b>>16)&1))>>16);
        if((b&0x7f800000)==0x7f800000) h=uint16_t((b>>16)|((b&0x7fffff)?0x40:0));
    } else {
        uint32_t sign=(b>>16)&0x8000, m=b&0x7fffff; int e=int((b>>23)&255)-127;
        if(e==128) h=uint16_t(sign|0x7c00|(m?0x200:0));
        else if(e>15) h=uint16_t(sign|0x7c00);
        else if(e>=-14) h=uint16_t(sign|((uint32_t(e+15)<<10)+rounded(m,13)));
        else if(e>=-25) h=uint16_t(sign|rounded(m|0x800000,unsigned(-e-1)));
        else h=uint16_t(sign);
    }
    memcpy(p,&h,2);
}
void reduce(float* dst,const char* src,size_t count,lcclDataType_t dt,lcclOp_t op) {
    if(dt==LCCL_F32 && op!=LCCL_MAX) {
        const float* in=reinterpret_cast<const float*>(src);
        for(size_t j=0;j<count;++j) dst[j]+=in[j];
        return;
    }
    size_t i=0;
#ifdef __ARM_NEON
    if(dt==LCCL_F32) for(;i+4<=count;i+=4) {
        float32x4_t a=vld1q_f32(dst+i),b=vld1q_f32(reinterpret_cast<const float*>(src)+i);
        vst1q_f32(dst+i,op==LCCL_MAX?vmaxq_f32(a,b):vaddq_f32(a,b));
    }
#endif
    size_t w=width(dt);
    for(;i<count;++i) { float f=decode(src+i*w,dt); dst[i]=op==LCCL_MAX?std::fmax(dst[i],f):dst[i]+f; }
}
}
struct lcclComm {
    int n,rank,streams,timeout; size_t chunk; uint64_t sequence=0; std::atomic<bool> failed{false};
    std::vector<Socket> sockets; std::mutex call;
    lcclComm(int n_,int r,int s,int t):n(n_),rank(r),streams(s),timeout(t),sockets(size_t(n_)*s) { chunk=size_t(envint("LCCL_CHUNK",512*1024,64*1024*1024)); require(chunk%4==0); }
    Deadline deadline() const { return Clock::now()+std::chrono::seconds(timeout); }
    int fd(int p,int s) { return sockets[size_t(p)*streams+s].fd; }
    void abort() { failed=true; for(auto& s:sockets) if(s.fd>=0) shutdown(s.fd,SHUT_RDWR); }
    std::vector<std::thread> workers;
    std::mutex work_mutex;
    std::condition_variable work_ready, work_done;
    bool stopping=false;
    size_t generation=0, pending=0;
    std::atomic<size_t> next_job{0};
    std::atomic<int> work_error{0};
    std::vector<std::pair<int,int>> jobs;
    std::function<void(int,int)> task;
    std::vector<std::vector<char>> scratch;
    void stop_workers() {
        { std::lock_guard<std::mutex> lock(work_mutex); stopping=true; }
        work_ready.notify_all();
        for(auto& w:workers) w.join();
        workers.clear();
    }
    ~lcclComm() { stop_workers(); }
    void start_workers() {
        if(!workers.empty() || n==1) return;
        try {
            for(int i=0;i<2*(n-1)*streams;++i) workers.emplace_back([this] {
                size_t seen=0;
                for(;;) {
                    std::unique_lock<std::mutex> lock(work_mutex);
                    work_ready.wait(lock,[&] { return stopping || generation!=seen; });
                    if(stopping) return;
                    seen=generation; lock.unlock();
                    for(size_t j;(j=next_job.fetch_add(1))<jobs.size();) {
                        try { task(jobs[j].first,jobs[j].second); }
                        catch(const Failure& e) { int expected=0; work_error.compare_exchange_strong(expected,e.code); abort(); }
                        catch(...) { int expected=0; work_error.compare_exchange_strong(expected,LCCL_SYSTEM_ERROR); abort(); }
                    }
                    lock.lock();
                    if(--pending==0) work_done.notify_one();
                }
            });
        } catch(...) { stop_workers(); throw; }
    }
    template<class F> void parallel(F fn,bool duplex=false) {
        if(n==1) return;
        start_workers();
        std::unique_lock<std::mutex> lock(work_mutex);
        jobs.clear();
        for(int p=0;p<n;++p) if(p!=rank)
            for(int s=0;s<streams*(duplex?2:1);++s) jobs.emplace_back(p,s);
        task=fn; next_job=0; work_error=0; pending=workers.size(); ++generation;
        work_ready.notify_all();
        work_done.wait(lock,[&] { return pending==0; });
        task=nullptr;
        if(work_error) throw Failure{static_cast<lcclResult_t>(work_error.load())};
    }
    void header(int kind,size_t count,lcclDataType_t dt,int op,Deadline end) {
        // Fixed-width network byte order metadata catches incompatible collective calls.
        uint32_t h[]={htonl(0x4c43434d),htonl(1),htonl(uint32_t(sequence>>32)),htonl(uint32_t(sequence)),
            htonl(uint32_t(kind)),htonl(uint32_t(count>>32)),htonl(uint32_t(count)),htonl(uint32_t(dt)),htonl(uint32_t(op))};
        ++sequence;
        parallel([&](int p,int s) { uint32_t other[9]; exchange(fd(p,s),h,sizeof(h),other,sizeof(other),end); require(memcmp(h,other,sizeof(h))==0,LCCL_PEER_ERROR); });
    }
    // Stripe configurable chunks over streams; directional callers can progress
    // independently without waiting for the reverse direction.
    void transfer(int peer,int stream,const char* src,size_t ns,char* dst,size_t nr,Deadline end) {
        size_t max=std::max(ns,nr);
        for(size_t off=size_t(stream)*chunk;off<max;off+=size_t(streams)*chunk) {
            size_t a=off<ns?std::min(chunk,ns-off):0,b=off<nr?std::min(chunk,nr-off):0;
            exchange(fd(peer,stream),a?src+off:nullptr,a,b?dst+off:nullptr,b,end);
        }
    }
};
namespace {
template<class F> lcclResult_t guarded(lcclComm_t c,F f) {
    if(!c) return LCCL_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(c->call);
    try { require(!c->failed,LCCL_PEER_ERROR); f(c->deadline()); return LCCL_SUCCESS; }
    catch(const Failure& e) { c->abort(); return e.code; } catch(const std::exception& e) { fprintf(stderr,"[lccl] collective: %s\n",e.what()); c->abort(); return LCCL_SYSTEM_ERROR; }
    catch(...) { c->abort(); return LCCL_SYSTEM_ERROR; }
}
size_t bytes(size_t count,lcclDataType_t dt) { auto w=width(dt); require(count<=SIZE_MAX/w); return count*w; }
void buffers(const void* s,void* r,size_t count) { require(!count || (s && r)); }
std::vector<size_t> shards(size_t count,int n) {
    std::vector<size_t> offsets(size_t(n)+1); for(int p=0;p<n;++p) offsets[p+1]=offsets[p]+count/size_t(n)+(size_t(p)<count%size_t(n)); return offsets;
}
void scatter(lcclComm_t c,const char* src,char* dst,const std::vector<size_t>& off,lcclDataType_t dt,lcclOp_t op,Deadline end) {
    require(op>=LCCL_SUM && op<=LCCL_MAX); size_t w=width(dt),own=off[c->rank+1]-off[c->rank];
    // Reduce-scatter's exact in-place output can overlap an outgoing shard.
    bool direct=dt==LCCL_F32 && (dst!=src || c->rank==0);
    std::vector<float> storage(direct?0:own);
    float* acc=direct?reinterpret_cast<float*>(dst):storage.data();
    if(dt==LCCL_F32) { if(own) memmove(acc,src+off[c->rank]*w,own*w); }
    else for(size_t i=0;i<own;++i) acc[i]=decode(src+(off[c->rank]+i)*w,dt);
    // Keep every peer draining independently. Only reduction into the same
    // output chunk needs exclusion; neither socket I/O nor sending holds a lock.
    size_t nr=own*w;
    std::vector<std::mutex> locks((nr+c->chunk-1)/c->chunk);
    c->scratch.resize(size_t(c->n)*c->streams);
    for(int p=0;p<c->n;++p) if(p!=c->rank)
        for(int stream=0;stream<c->streams;++stream)
            c->scratch[size_t(p)*c->streams+stream].resize(std::min(c->chunk,nr));
    c->parallel([&](int p,int job) {
        if(job<c->streams) {
            c->transfer(p,job,src?src+off[p]*w:nullptr,(off[p+1]-off[p])*w,nullptr,0,end);
            return;
        }
        int stream=job-c->streams;
        auto& incoming=c->scratch[size_t(p)*c->streams+stream];
        for(size_t pos=size_t(stream)*c->chunk;pos<nr;pos+=size_t(c->streams)*c->chunk) {
            size_t b=std::min(c->chunk,nr-pos);
            exchange(c->fd(p,stream),nullptr,0,incoming.data(),b,end);
            std::lock_guard<std::mutex> lock(locks[pos/c->chunk]);
            reduce(acc+pos/w,incoming.data(),b/w,dt,op);
        }
    },true);
    if(dt==LCCL_F32) {
        if(op==LCCL_AVG) for(size_t i=0;i<own;++i) acc[i]/=c->n;
        if(!direct && own) memcpy(dst,acc,own*w);
    } else for(size_t i=0;i<own;++i) encode(dst+i*w,op==LCCL_AVG?acc[i]/c->n:acc[i],dt);
}
void gather(lcclComm_t c,const char* src,char* dst,const std::vector<size_t>& off,lcclDataType_t dt,Deadline end) {
    size_t w=width(dt),ns=(off[c->rank+1]-off[c->rank])*w;
    if(ns) memmove(dst+off[c->rank]*w,src,ns);
    c->parallel([&](int p,int s) {
        if(s<c->streams) c->transfer(p,s,ns?dst+off[c->rank]*w:nullptr,ns,nullptr,0,end);
        else c->transfer(p,s-c->streams,nullptr,0,dst?dst+off[p]*w:nullptr,(off[p+1]-off[p])*w,end);
    },true);
}
}
extern "C" {
lcclResult_t lcclCommInitRank(lcclComm_t* out,int n,int rank,const char* mesh,const char* bootstrap) {
    if(!out) return LCCL_INVALID_ARGUMENT;
    *out=nullptr;
    try {
        require(n>0 && n<=1024 && rank>=0 && rank<n && bootstrap);
        int streams=envint("LCCL_STREAMS",3,64),timeout=envint("LCCL_TIMEOUT_S",10,86400);
        std::string boot(bootstrap); auto colon=boot.rfind(':'); require(colon!=std::string::npos);
        std::string portstr=boot.substr(colon+1); char* tail; long port=strtol(portstr.c_str(),&tail,10);
        require(!portstr.empty() && !*tail && port>0 && port+n<=65535);
        auto bootstrap_addr=address(boot.substr(0,colon),int(port));
        std::vector<std::vector<std::string>> links(n,std::vector<std::string>(n,"127.0.0.1"));
        if(mesh && *mesh) {
            std::ifstream in(mesh); require(bool(in)); Parser parser{std::string(std::istreambuf_iterator<char>(in),{})};
            Json j=parser.parse(); parser.ws(); require(parser.p==parser.s.size());
            for(int i=0;i<n;++i) for(int k=0;k<n;++k) if(i!=k) {
                links[i][k]=j.children.at("links").children.at(std::to_string(i)).children.at(std::to_string(k)).value;
                require(!links[i][k].empty());
            }
        }
        auto c=std::make_unique<lcclComm>(n,rank,streams,timeout); auto end=c->deadline();
        auto listener=listen_on(int(port)+1+rank);
        // Rank 0 rendezvous verifies ranks/world/stream count before direct connections.
        uint32_t hello[]={htonl(0x4c43434d),htonl(uint32_t(n)),htonl(uint32_t(rank)),htonl(uint32_t(streams)),htonl(uint32_t(c->chunk))};
        if(rank==0) {
            auto store=listen_on(int(port)); std::vector<Socket> clients; std::vector<bool> seen(n); seen[0]=true;
            for(int i=1;i<n;) {
                auto s=accept_one(store.fd,end); uint32_t h[5];
                try { exchange(s.fd,nullptr,0,h,sizeof(h),end); }
                catch(const Failure& e) {          // peer hung up before saying hello (stale retry): wait for the next
                    if(e.code!=LCCL_PEER_ERROR) throw;
                    if(getenv("LCCL_DEBUG")) fprintf(stderr,"[lccl] bootstrap: dropped a client that closed before hello\n");
                    continue;
                }
                unsigned r=ntohl(h[2]); require(h[0]==hello[0] && h[1]==hello[1] && h[3]==hello[3] && h[4]==hello[4] && r<unsigned(n) && !seen[r],LCCL_PEER_ERROR);
                seen[r]=true; clients.push_back(std::move(s)); ++i;
            }
            for(auto& s:clients) exchange(s.fd,hello,4,nullptr,0,end);
        } else {
            auto s=connect_to(bootstrap_addr,nullptr,end); uint32_t ack;
            exchange(s.fd,hello,sizeof(hello),&ack,4,end); require(ack==hello[0],LCCL_PEER_ERROR);
        }
        for(int p=rank+1;p<n;++p) for(int stream=0;stream<streams;++stream) {
            auto remote=address(links[p][rank],int(port)+1+p),local=address(links[rank][p],0);
            auto s=connect_to(remote,&local,end); uint32_t h[]={htonl(uint32_t(rank)),htonl(uint32_t(stream))};
            exchange(s.fd,h,sizeof(h),nullptr,0,end); c->sockets[size_t(p)*streams+stream]=std::move(s);
        }
        for(int i=0;i<rank*streams;++i) {
            auto s=accept_one(listener.fd,end); uint32_t h[2]; exchange(s.fd,nullptr,0,h,sizeof(h),end);
            unsigned p=ntohl(h[0]),stream=ntohl(h[1]); require(p<unsigned(rank) && stream<unsigned(streams),LCCL_PEER_ERROR);
            auto& slot=c->sockets[size_t(p)*streams+stream]; require(slot.fd<0,LCCL_PEER_ERROR); slot=std::move(s);
        }
        c->header(0,0,LCCL_F32,0,end);
        for(auto& socket:c->sockets) if(socket.fd>=0) require(fcntl(socket.fd,F_SETFL,0)==0,LCCL_SYSTEM_ERROR);
        *out=c.release(); return LCCL_SUCCESS;
    } catch(const Failure& e) { return e.code; } catch(const std::out_of_range&) { return LCCL_INVALID_ARGUMENT; }
      catch(const std::exception& e) { fprintf(stderr,"[lccl] init: %s\n",e.what()); return LCCL_SYSTEM_ERROR; }
      catch(...) { fprintf(stderr,"[lccl] init: unknown exception\n"); return LCCL_SYSTEM_ERROR; }
}
lcclResult_t lcclAllReduce(const void* s,void* r,size_t count,lcclDataType_t dt,lcclOp_t op,lcclComm_t c) {
    return guarded(c,[&](Deadline end) { buffers(s,r,count); bytes(count,dt); require(op>=LCCL_SUM && op<=LCCL_MAX);
        c->header(1,count,dt,op,end); auto off=shards(count,c->n);
        char* local=count?static_cast<char*>(r)+off[c->rank]*width(dt):nullptr;
        scatter(c,static_cast<const char*>(s),local,off,dt,op,end);
        gather(c,local,static_cast<char*>(r),off,dt,end);
    });
}
lcclResult_t lcclReduceScatter(const void* s,void* r,size_t count,lcclDataType_t dt,lcclOp_t op,lcclComm_t c) {
    return guarded(c,[&](Deadline end) { buffers(s,r,count); require(count<=SIZE_MAX/size_t(c->n)); bytes(count*c->n,dt);
        require(op>=LCCL_SUM && op<=LCCL_MAX); c->header(2,count,dt,op,end);
        scatter(c,static_cast<const char*>(s),static_cast<char*>(r),shards(count*c->n,c->n),dt,op,end); });
}
lcclResult_t lcclAllGather(const void* s,void* r,size_t count,lcclDataType_t dt,lcclComm_t c) {
    return guarded(c,[&](Deadline end) { buffers(s,r,count); require(count<=SIZE_MAX/size_t(c->n)); bytes(count*c->n,dt);
        c->header(3,count,dt,0,end); gather(c,static_cast<const char*>(s),static_cast<char*>(r),shards(count*c->n,c->n),dt,end); });
}
lcclResult_t lcclBroadcast(const void* s,void* r,size_t count,lcclDataType_t dt,int root,lcclComm_t c) {
    return guarded(c,[&](Deadline end) { require(root>=0 && root<c->n); require(!count || (r && (c->rank!=root || s)));
        size_t nb=bytes(count,dt); c->header(4,count,dt,root,end);
        if(c->rank==root && nb) memmove(r,s,nb);
        c->parallel([&](int p,int stream) { if(c->rank==root) c->transfer(p,stream,static_cast<char*>(r),nb,nullptr,0,end);
            else if(p==root) c->transfer(p,stream,nullptr,0,static_cast<char*>(r),nb,end); });
    });
}
lcclResult_t lcclBarrier(lcclComm_t c) { return guarded(c,[&](Deadline end) { c->header(5,0,LCCL_F32,0,end); }); }
lcclResult_t lcclCommDestroy(lcclComm_t c) { delete c; return LCCL_SUCCESS; }
const char* lcclGetErrorString(lcclResult_t e) {
    switch(e) { case LCCL_SUCCESS:return "success"; case LCCL_INVALID_ARGUMENT:return "invalid argument or mesh configuration";
        case LCCL_TIMEOUT:return "LCCL deadline exceeded"; case LCCL_PEER_ERROR:return "peer disconnected, collective mismatch, or communicator failed";
        default:return "LCCL system error"; }
}
}
