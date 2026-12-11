problem = "Ellipsoid";
%problem = "Rosenbrock";
%problem = "Ackley";
%problem = "Griewank";
%problem = "Rastrigin";
d = 10;
if d <= 30
    maxfe=11*d;
    L = 20 * d + 1;
    %L = 2 * d;
    C = 2^5;
else
    maxfe=1000;
    L = 20 * d + 1;
    C = 2^-5;
end
numrun = 20;
vs = zeros(1,numrun);
fs = zeros(maxfe, numrun);
as = zeros(maxfe, numrun);
ts = zeros(1, numrun);
selaccs = zeros(1, numrun);
%for problem = ["Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin"]
problems1 = ["Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin"];
problems1 = ["Rosenbrock", "Rastrigin"];
problems1 = ["Ellipsoid", "Ackley", "Griewank"];

%Ds = [10, 30, 50, 100];
problem_ids = [1,7,16,22,24,25];
problem_ids = [10, 16, 19];
problems = [repmat("cec05_func-", 1, length(problem_ids)) + string(problem_ids)];
%problems1 = [problems1, problems];
%problems1 = problems;

for d = [20, 100]
   if d <= 30
    maxfe=11*d;
    L = 20 * d + 1;
    %L = 2 * d;
    C = 2^5;
else
    maxfe=1000;
    L = 20 * d + 1;
    C = 2^-5;
   end 
vs = zeros(1,numrun);
fs = zeros(maxfe, numrun);
as = zeros(maxfe, numrun);
ts = zeros(1, numrun);
selaccs = zeros(1, numrun);
for problem = problems1%[1,7,16,22,24,25]
%for problem = [10, 16, 19]
%for problem = ["Ellipsoid"]
%problem = "cec05_func-" + num2str(problem);
% ELDR-SAHO
fprintf("ELDR-SAHO d=%d\n", d);
parfor i = 1:numrun
%[gfs, gas] = ELDR_SAHO_MS(problem, d, maxfe, 4*d+1, "multiquadric");
%[gfs, gas] = ELDR_SAHO_MS(problem, d, maxfe, 5*d+1, "multiquadric");
%[gfs, gas, acc] = ELDR_SAHO(problem, d, maxfe, L, NaN, "multiquadric");
tic
%[gfs, gas, acc] = ELDR_SAHO(problem, d, maxfe);
%[gfs, gas, acc] = fELDR_SAHO(problem, d, maxfe);
[gfs, gas, acc] = ELDR_SAHO_CAIS(problem, d, maxfe);
%[gfs, gas, acc] = SAHO(problem, d, maxfe);
ts(i) = toc;
%gfs(maxfe)
vs(i) = gfs(maxfe);
fs(:,i) = gfs';
as(:,i) = gas';
selaccs(i) = acc;
%figure
%plot(1:length(gas), gas)
%shg
end
fprintf("%s, mean=%e, std=%e, selacc=%f, time=%f\n", problem, mean(vs), std(vs), mean(selaccs), mean(ts));
disp(ts);
% fELDR-SAHO with fast training
fprintf("fELDR-SAHO d=%d\n", d);
parfor i = 1:numrun
%[gfs, gas] = ELDR_SAHO_MS(problem, d, maxfe, 4*d+1, "multiquadric");
%[gfs, gas] = ELDR_SAHO_MS(problem, d, maxfe, 5*d+1, "multiquadric");
%[gfs, gas, acc] = ELDR_SAHO(problem, d, maxfe, L, NaN, "multiquadric");
tic
%[gfs, gas, acc] = ELDR_SAHO(problem, d, maxfe);
%[gfs, gas, acc] = fELDR_SAHO(problem, d, maxfe);
[gfs, gas, acc] = fELDR_SAHO_only_train(problem, d, maxfe);
%[gfs, gas, acc] = ELDR_SAHO_CAIS(problem, d, maxfe);
%[gfs, gas, acc] = SAHO(problem, d, maxfe);
ts(i) = toc;
%gfs(maxfe)
vs(i) = gfs(maxfe);
fs(:,i) = gfs';
as(:,i) = gas';
selaccs(i) = acc;
%figure
%plot(1:length(gas), gas)
%shg
end
fprintf("%s, mean=%e, std=%e, selacc=%f, time=%f\n", problem, mean(vs), std(vs), mean(selaccs), mean(ts));
disp(ts);
% fELDR-SAHO
fprintf("fELDR-SAHO2 d=%d\n", d);
parfor i = 1:numrun
%[gfs, gas] = ELDR_SAHO_MS(problem, d, maxfe, 4*d+1, "multiquadric");
%[gfs, gas] = ELDR_SAHO_MS(problem, d, maxfe, 5*d+1, "multiquadric");
%[gfs, gas, acc] = ELDR_SAHO(problem, d, maxfe, L, NaN, "multiquadric");
tic
%[gfs, gas, acc] = ELDR_SAHO(problem, d, maxfe);
[gfs, gas, acc] = fELDR_SAHO(problem, d, maxfe);
%[gfs, gas, acc] = ELDR_SAHO_CAIS(problem, d, maxfe);
%[gfs, gas, acc] = SAHO(problem, d, maxfe);
ts(i) = toc;
%gfs(maxfe)
vs(i) = gfs(maxfe);
fs(:,i) = gfs';
as(:,i) = gas';
selaccs(i) = acc;
%figure
%plot(1:length(gas), gas)
%shg
end
fprintf("%s, mean=%e, std=%e, selacc=%f, time=%f\n", problem, mean(vs), std(vs), mean(selaccs), mean(ts));
disp(ts);
% figure
% semilogy(1:maxfe, mean(fs, 2));
% shg
% figure
% plot(1:maxfe, mean(as, 2));
%shg
end
end