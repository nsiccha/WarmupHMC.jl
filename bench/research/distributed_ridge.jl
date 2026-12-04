# Independent collective-ridge evidence. Run in a resolved package environment:
#   julia --project=. bench/research/distributed_ridge.jl bench/research/results/ridge-results.json
# The comparison switches two private fit/restart controls together. It changes
# no statistical target or public sampling controls between arms. Runs are serial.
# Run in an isolated process: this file replaces two private methods to switch arms.
using WarmupHMC, Random, LinearAlgebra, Statistics, LogDensityProblems
import MCMCDiagnosticTools as MDT
import JSON
BLAS.set_num_threads(1)

# Independent targets, specified before sampling. No reporter data or draws.
abstract type RidgeProbe end
struct StudentRidge <: RidgeProbe
    dimension::Int
    df::Float64
    coupling::Float64
end
struct CurvedRidge <: RidgeProbe
    dimension::Int
    bend::Float64
end
struct FunnelProbe <: RidgeProbe
    dimension::Int
    logscale_sd::Float64
end
struct IndependentStudent <: RidgeProbe
    dimension::Int
    df::Float64
end
LogDensityProblems.dimension(t::RidgeProbe) = t.dimension
LogDensityProblems.capabilities(::Type{<:RidgeProbe}) = LogDensityProblems.LogDensityOrder{1}()
function LogDensityProblems.logdensity_and_gradient(t::StudentRidge, x)
    z = x[1]
    e = @view(x[2:end]) .+ t.coupling * z
    lp = -(t.df+1)/2 * log1p(z^2/t.df) - sum(abs2,e)/2
    g = [-((t.df+1)*z/(t.df+z^2)) - t.coupling*sum(e); -e]
    lp, g
end
function LogDensityProblems.logdensity_and_gradient(t::CurvedRidge, x)
    z = x[1]
    e = @view(x[2:end]) .+ z .+ t.bend*(z^2-1)
    lp = -(z^2 + sum(abs2,e))/2
    lp, [-z-(1+2t.bend*z)*sum(e); -e]
end
function LogDensityProblems.logdensity_and_gradient(t::FunnelProbe, x)
    z = x[1]
    e = @view(x[2:end])
    invvar = exp(-2z)
    ss = sum(abs2,e)*invvar
    lp = -z^2/(2t.logscale_sd^2) -(length(x)-1)*z - ss/2
    lp, [-z/t.logscale_sd^2-(length(x)-1)+ss; -invvar.*e]
end
function LogDensityProblems.logdensity_and_gradient(t::IndependentStudent, x)
    -(t.df+1)/2*sum(log1p.(x.^2 ./ t.df)), @. -(t.df+1)*x/(t.df+x^2)
end
LogDensityProblems.logdensity(t::RidgeProbe, x) = first(LogDensityProblems.logdensity_and_gradient(t,x))

function cloud(rng, d, m; df=Inf, coupling=1.0)
    z = isinf(df) ? randn(rng,m) : rand(rng,WarmupHMC.TDist(df),m)
    e = randn(rng,d-1,m)
    p = [z'; e .- coupling.*z']
    gz = isinf(df) ? -z : @. -(df+1)*z/(df+z^2)
    g = [gz' .- coupling.*sum(e;dims=1); -e]
    p,g
end

function mechanism()
    for (d,m,df,a) in ((65,256,Inf,1.),(257,256,Inf,1.),(1025,256,Inf,1.),
                       (4097,256,Inf,1.),(257,256,5.,1.),(2,256,Inf,10.))
        rng=Xoshiro(20261204)
        p,g=cloud(rng,d,m;df,coupling=a)
        pv,gv=cloud(rng,d,512;df,coupling=a)
        for enabled in (false,true)
            t=WarmupHMC.MatrixFactorization(WarmupHMC.SuccessiveReflections(d),Diagonal(ones(d)))
            loss=WarmupHMC._fit_scale_then_reflect!(t,p,g;collective_reflection=enabled)
            println((;d,m,df,coupling=a,enabled,loss,heldout=WarmupHMC._frame_loss(t,pv,gv),
                     reflections=length(t.m1.idxs)))
        end
    end
end

struct LogGammaRidge <: RidgeProbe
    dimension::Int
    shape::Float64
    df::Float64
end
function LogDensityProblems.logdensity_and_gradient(t::LogGammaRidge,x)
    z=x[1]; e=@view(x[2:end]) .+ z
    rates=t.shape.*exp.(e)
    ge=t.shape .- rates
    lp=-(t.df+1)/2*log1p(z^2/t.df)+t.shape*sum(e)-sum(rates)
    lp,[-(t.df+1)*z/(t.df+z^2)+sum(ge);ge]
end
struct ScaleRidge <: RidgeProbe
    dimension::Int
    logscale_sd::Float64
end
function LogDensityProblems.logdensity_and_gradient(t::ScaleRidge,x)
    z,s=x[1:2]; e=@view(x[3:end]) .+ z
    invvar=exp(-2s); ss=sum(abs2,e)*invvar
    lp=-z^2/2-s^2/(2t.logscale_sd^2)-(length(x)-2)*s-ss/2
    lp,[-z-sum(e)*invvar;-s/t.logscale_sd^2-(length(x)-2)+ss;-e.*invvar]
end

struct LogitBetaRidge <: RidgeProbe
    dimension::Int
    alpha::Float64
    beta::Float64
    df::Float64
end
function LogDensityProblems.logdensity_and_gradient(t::LogitBetaRidge,x)
    z=x[1]; e=@view(x[2:end]) .+ z
    lp=-(t.df+1)/2*log1p(z^2/t.df)+t.alpha*sum(e)-(t.alpha+t.beta)*sum(WarmupHMC.log1pexp,e)
    ge=@. t.alpha-(t.alpha+t.beta)/(1+exp(-e))
    lp,[-(t.df+1)*z/(t.df+z^2)+sum(ge);ge]
end

# Only this experimental wrapper switches arms. Public sampler keywords and
# both arms' initialization, stopping, and trajectory rules stay identical.
@eval WarmupHMC begin
    const RIDGE_EXPERIMENT_ENABLED=Ref(true)
    update_loss!(t::ScaleThenReflect,p,g;kwargs...) =
        _fit_scale_then_reflect!(t,p,g;collective_reflection=RIDGE_EXPERIMENT_ENABLED[],kwargs...)
    _metric_change_condition(scale_options,active,p,g;kwargs...) =
        _metric_change_condition_impl(scale_options,active,p,g;collective_restart=RIDGE_EXPERIMENT_ENABLED[],kwargs...)
end

function experiment(name,target;draws=500,seeds=20261204 .+ (1:4),recording_target=256,
                    default_init=false)
    rows=[]
    for enabled in (false,true)
        WarmupHMC.RIDGE_EXPERIMENT_ENABLED[]=enabled
        results=[]
        for seed in seeds
            rng=Xoshiro(seed)
            # Same dispersed starts in both arms. Student-ridge starts use
            # model coordinates; the metric learns its own direction online.
            x=0.25randn(Xoshiro(seed+100),LogDensityProblems.dimension(target))
            init=default_init ? missing : (;position=x,scale=Diagonal(ones(length(x))))
            elapsed=@elapsed result=adaptive_warmup_mcmc(rng,target;init,n_draws=draws,
                recording_target,progress=nothing,monitor_ess=false)
            push!(results,result)
            println((;name,enabled,seed,elapsed,gradients=result.total_evaluation_counter,
                divergences=result.n_divergent_samples,reflections=length(result.scale_options.adaptive.m1.idxs)))
        end
        n=minimum(size(r.posterior_position,2) for r in results)
        x=permutedims(stack(r.posterior_position[:,end-n+1:end] for r in results),(2,3,1))
        row=(;name,enabled,draws=n,chains=length(results),seeds=collect(seeds),
            target_type=string(typeof(target)),target_parameters=NamedTuple{fieldnames(typeof(target))}(Tuple(getfield(target,f) for f in fieldnames(typeof(target)))),
            recording_target,default_init,
            rhat=maximum(MDT.rhat(x)),bulk=minimum(MDT.ess(x;kind=:bulk)),
            tail=minimum(MDT.ess(x;kind=:tail)),
            divergences=sum(r.n_divergent_samples for r in results),
            gradients=sum(r.total_evaluation_counter for r in results),
            sampling_gradients=sum(r.sampling_evaluation_counter for r in results),
            z_quantiles=quantile(vec(x[:,:,1]),[.05,.5,.95]),
            z_mean=mean(x[:,:,1]),z_sd=std(x[:,:,1]))
        push!(rows,row)
        println("SUMMARY ",JSON.json(row))
    end
    rows
end

function validate_distributed_ridges(output)
    validation_rows=[]
    for (name,target) in (
            ("student_ridge_33",StudentRidge(33,5.,2.)),
            ("student_ridge_257",StudentRidge(257,7.,1.)),
            ("loggamma_ridge_257",LogGammaRidge(257,2.,5.)),
            ("logitbeta_ridge_129",LogitBetaRidge(129,2.,3.,5.)),
            ("scale_ridge_129",ScaleRidge(129,.3)),
            ("curved_ridge_129",CurvedRidge(129,.15)),
            ("independent_student_65_df3",IndependentStudent(65,3.)),
            ("funnel_33_sd125",FunnelProbe(33,1.25)))
        for batch in 1:3
            append!(validation_rows,experiment(name*"_batch$batch",target;draws=1000,
                seeds=20261300 .+ (10batch .+ (1:4)),recording_target=1000))
        end
    end
    mkpath(dirname(abspath(output)))
    open(output,"w") do io
        JSON.print(io,validation_rows)
    end
    nothing

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the output JSON path")
    validate_distributed_ridges(ARGS[1])
end
