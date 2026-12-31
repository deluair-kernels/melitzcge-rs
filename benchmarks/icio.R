args <- commandArgs(trailingOnly = TRUE)
stream <- file(args[1], "rb")
n <- 36L
cases <- 4L*n*n
read_matrix <- function(rows, cols) {
    matrix(readBin(stream, "double", n = rows*cols, endian = "little"), rows, cols)
}
a <- read_matrix(n,n)
demand <- read_matrix(cases,n)
capacity <- read_matrix(cases,n)
close(stream)
sweep_orders <- function(x) {
    for (step in seq_len(32L)) {
        for (i in seq_len(n)) {
            x[,i] <- pmin.int(demand[,i] + x %*% a[,i], capacity[,i])
        }
    }
    x
}
for (run in seq_len(10L)) {
    x <- matrix(0, cases, n)
    start <- proc.time()[["elapsed"]]
    result <- sweep_orders(x)
    elapsed <- proc.time()[["elapsed"]] - start
    if (run > 1L) cat(elapsed*1000, "\n")
}
writeBin(as.double(result), args[2], endian = "little")
