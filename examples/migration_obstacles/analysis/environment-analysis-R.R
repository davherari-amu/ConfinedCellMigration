# R packages of the analysis environment that conda does not provide: ARTool and its
# dependencies, at the versions used in the article, in installation order.
# Run with the analysis environment activated:
#   Rscript analysis/environment-analysis-R.R
# Each package is compiled from its CRAN source; packages already installed at the
# pinned version are skipped.

pinned <- c(
  "abind"          = "1.4-8",
  "backports"      = "1.5.1",
  "carData"        = "3.0-6",
  "cowplot"        = "1.2.0",
  "Deriv"          = "4.3.5",
  "Formula"        = "1.2-6",
  "fracdiff"       = "1.5-4",
  "generics"       = "0.1.4",
  "magrittr"       = "2.0.5",
  "MatrixModels"   = "0.5-4",
  "mgcv"           = "1.9-4",
  "nnet"           = "7.3-21",
  "pkgconfig"      = "2.0.3",
  "plyr"           = "1.8.9",
  "RcppArmadillo"  = "15.6.0-1",
  "SparseM"        = "1.84-2",
  "stringi"        = "1.8.9",
  "survival"       = "3.8-11",
  "tidyselect"     = "1.2.1",
  "timeDate"       = "4052.112",
  "urca"           = "1.3-4",
  "utf8"           = "1.2.6",
  "zoo"            = "1.9-0",
  "lmtest"         = "0.9-40",
  "pillar"         = "1.11.1",
  "purrr"          = "1.2.2",
  "quantreg"       = "6.1",
  "stringr"        = "1.6.0",
  "forecast"       = "9.0.2",
  "tibble"         = "3.3.1",
  "dplyr"          = "1.2.1",
  "tidyr"          = "1.3.2",
  "broom"          = "1.0.13",
  "modelr"         = "0.1.11",
  "doBy"           = "4.7.2",
  "pbkrtest"       = "0.5.5",
  "car"            = "3.1-5",
  "ARTool"         = "0.11.2"
)

cran <- "https://cloud.r-project.org/src/contrib"
options(timeout = 600)

installed_version <- function(pkg) {
  suppressWarnings(utils::packageDescription(pkg, fields = "Version"))
}

for (pkg in names(pinned)) {
  version <- pinned[[pkg]]
  if (identical(installed_version(pkg), version)) next
  tarball <- file.path(tempdir(), sprintf("%s_%s.tar.gz", pkg, version))
  # The current version is in contrib/, older ones in contrib/Archive/<pkg>/
  urls <- c(sprintf("%s/%s_%s.tar.gz", cran, pkg, version),
            sprintf("%s/Archive/%s/%s_%s.tar.gz", cran, pkg, pkg, version))
  found <- FALSE
  for (url in urls) {
    found <- tryCatch(utils::download.file(url, tarball, quiet = TRUE) == 0,
                      error = function(e) FALSE, warning = function(w) FALSE)
    if (found) break
  }
  if (!found) stop("cannot download ", pkg, " ", version, " from CRAN")
  utils::install.packages(tarball, repos = NULL, type = "source")
  if (!identical(installed_version(pkg), version)) {
    stop("installation of ", pkg, " ", version, " failed")
  }
}

cat("All", length(pinned), "packages installed at the pinned versions.\n")
