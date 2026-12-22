# Run from the repository root after analyze.py
library(GD)
stopifnot(as.character(packageVersion("GD"))=="10.9")
set.seed(20261013)
# Geometric endpoints can differ from the true extrema by roundoff, excluding
# one otherwise valid observation in cut(). Preserve GD's inner boundaries
# and snap only the two endpoints to the exact observed range.
original_disc <- GD::disc
endpoint_disc <- function(var,n,method="quantile",ManualItv) {
  ans <- if(missing(ManualItv)) original_disc(var,n,method) else original_disc(var,n,method,ManualItv)
  if(method!="manual") { ans$itv[1] <- min(ans$var); ans$itv[length(ans$itv)] <- max(ans$var) }
  ans
}
assignInNamespace("disc",endpoint_disc,ns="GD")
disc <- endpoint_disc
methods <- c("equal","natural","quantile","geometric","sd")
continuous <- c("T","P","SW","VPD","Ndep","DEM")
factors <- c(continuous,"LC")
form <- y ~ T + P + SW + VPD + Ndep + DEM + LC

d <- read.csv("data/drivers.csv")
grid <- read.csv("results/grid.csv")
d$y <- grid$mean_NEP_gCm2yr[match(d$cell_id,grid$cell_id)]
stopifnot(!anyNA(d), nrow(d)==6948)
d$LC <- factor(d$LC)
fit <- gdm(form,continuous_variable=continuous,data=d[,c("y",factors)],discmethod=methods,discitv=3:7)
z <- data.frame(cell_id=d$cell_id,LC=as.integer(as.character(d$LC)))
for(v in continuous){
  opt <- fit$Discretization[[v]]
  z[[v]] <- as.integer(cut(d[[v]],opt$itv,include.lowest=TRUE))
}
write.csv(z,"results/optimized_strata.csv",row.names=FALSE)
write.csv(fit$Factor.detector$Factor,"results/optimized_q.csv",row.names=FALSE)
