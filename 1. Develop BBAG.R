# Run with Rscript from any directory. Optional arguments: cohort and survey year.
root <- "D:/biobehavior_age"
years <- list(CHARLS = c(2013, 2015), HRS = seq(2014, 2020, 2),
              KLoSA = seq(2010, 2018, 2), LASI = 2017, MHAS = c(2015, 2018),
              SHARE = c(2010, 2013, 2015, 2017, 2019))
features <- c("Gender", "Education", "Cognitive_Score_10", "Functional_Ability_10",
              "Wellbeing_10", "Physical_Activity", "Alcohol_Consumption",
              "Unhealthy_Weight", "Sleep_Problem", "High_BP", "Diabetes",
              "Heart_Disease", "Visual_Impairment", "Hearing_Impairment")
analysis_fields <- c("Marital_Status", "Household_Wealth_Cat_4", "Health_Insurance",
                     "Curr_Working", "Outpatient", "Inpatient", "Outpatient_Num", "Inpatient_Num")
bounds <- list(num_leaves = c(2L, 100L), learning_rate = c(.01, 1),
               min_data_in_leaf = c(10L, 200L), num_iterations = c(100L, 200L),
               max_depth = c(1L, 10L))
make_folds <- function(n, k) sample(rep(seq_len(k), length.out = n))

fit_wave <- function(d, cohort, year) {
  keep <- which(d$Year == year & d$Age >= 50 & complete.cases(d[features]))
  s <- d[keep, ]
  x <- as.matrix(as.data.frame(lapply(s[features], as.numeric)))
  y <- as.numeric(s$Age)
  seed <- match(cohort, names(years)) * 10000L + as.integer(year)
  set.seed(seed)
  tuning <- sample.int(nrow(s), floor(.8 * nrow(s)))
  inner <- make_folds(length(tuning), 5L)
  outer <- make_folds(nrow(s), 10L)
  base <- list(objective = "regression", metric = "rmse", feature_fraction = 1,
               min_gain_to_split = .001, feature_pre_filter = FALSE,
               num_threads = 2L, verbosity = -1L, seed = seed)
  tune_data <- lightgbm::lgb.Dataset(x[tuning, , drop = FALSE], label = y[tuning])
  evaluate <- function(num_leaves, learning_rate, min_data_in_leaf, num_iterations, max_depth) {
    params <- c(base, list(num_leaves = num_leaves, learning_rate = learning_rate,
                           min_data_in_leaf = min_data_in_leaf, max_depth = max_depth))
    cv <- lightgbm::lgb.cv(params, tune_data, nrounds = num_iterations,
                           folds = split(seq_along(inner), inner),
                           early_stopping_rounds = 50L, verbose = -1L)
    errors <- cv$record_evals$valid$rmse$eval
    list(Score = -min(unlist(errors)), rounds = which.min(unlist(errors)))
  }
  opt <- ParBayesianOptimization::bayesOpt(evaluate, bounds, initPoints = 10L,
            iters.n = 10L, acq = "ucb", verbose = 0L)
  history <- as.data.frame(opt$scoreSummary)
  best <- history[which.max(history$Score), , drop = FALSE]
  params <- c(base, as.list(best[setdiff(names(bounds), "num_iterations")]))
  pred <- rep(NA_real_, length(y))
  for (k in 1:10) {
    train <- outer != k
    model <- lightgbm::lgb.train(params, lightgbm::lgb.Dataset(x[train, ], label = y[train]),
                                 nrounds = best$rounds, verbose = -1L)
    pred[!train] <- predict(model, x[!train, , drop = FALSE])
  }
  stopifnot(all(is.finite(pred)))
  gap <- pred - y
  calibration <- lm(gap ~ y)
  s$source_row <- keep
  s$cohort <- cohort
  s$tuning_fold <- NA_integer_
  s$tuning_fold[tuning] <- inner
  s$oof_fold <- outer
  s$predicted_age <- pred
  s$raw_gap <- gap
  s$BBAG <- unname(residuals(calibration))
  s$BBAG_5y <- s$BBAG / 5
  s$analysis_complete <- complete.cases(s[analysis_fields])
  list(data = s, calibration = coef(calibration), best = best, tuning_history = history,
       metrics = c(n_clock = length(y), n_complete = sum(s$analysis_complete),
                   r = cor(pred, y), R2 = 1 - sum(gap^2) / sum((y - mean(y))^2),
                   MAE = mean(abs(gap)), RMSE = sqrt(mean(gap^2))),
       seed = seed, session = sessionInfo())
}

args <- commandArgs(trailingOnly = TRUE)
cohorts <- if (length(args)) args[1] else names(years)
stopifnot(length(args) <= 2L, all(cohorts %in% names(years)))
outdir <- file.path(root, "results", "bbag")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
for (cohort in cohorts) {
  d <- haven::read_dta(file.path(root, "data", paste0(cohort, ".dta")))
  selected <- if (length(args) == 2L) as.integer(args[2]) else years[[cohort]]
  stopifnot(all(selected %in% years[[cohort]]))
  for (year in selected) {
    message(cohort, " ", year)
    result <- fit_wave(d, cohort, year)
    print(result$metrics)
    saveRDS(result, file.path(outdir, paste0(cohort, "_", year, ".rds")))
  }
}
