methods = ["ELDR2", "RBF", "RankSVM", "ELM"];
max_L = 20;
num_iter = 20;
acts = ["sigmoid", "gaussian", "multiquadric"];
Cs = -5:5;
ds = [20, 100];
problems=["Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin"];
%problem_ids = [1,7,19,22,24,25];
%problems = [problems, repmat("cec17_func-", 1, length(problem_ids)) + string(problem_ids)];
problem_ids = [10, 16, 19];
problems = [problems, repmat("cec05_func-", 1, length(problem_ids)) + string(problem_ids)];
dname = "global_surrogate_performance_time";

fp = fopen("acc_result_ELDR2.csv", "w");
for d = ds
    ntrains = [2 * d, 5 * d];
    for ntrain = ntrains
        fname = sprintf("ELDR2-sigmoid-%dD-C1-%d.mat", d, ntrain);
        fname = fullfile(dname, fname);
        ELDR_SIG = load(fname, "results");
        ELDR_SIG = ELDR_SIG.results;
        fname = sprintf("ELDR2-gaussian-%dD-C-3-%d.mat", d, ntrain);
        fname = fullfile(dname, fname);
        ELDR_GAU = load(fname, "results");
        ELDR_GAU = ELDR_GAU.results;
        fname = sprintf("ELDR2-multiquadric-%dD-C-5-%d.mat", d, ntrain);
        fname = fullfile(dname, fname);
        ELDR_MQ = load(fname, "results");
        ELDR_MQ = ELDR_MQ.results;
        fname = sprintf("RBFS-%dD-%d.mat", d, ntrain);
        fname = fullfile(dname, fname);
        RBF = load(fname, "results");
        RBF = RBF.results;
        fname = sprintf("RankSVM-%dD-%d.mat", d, ntrain);
        fname = fullfile(dname, fname);
        RankSVM = load(fname, "results");
        RankSVM = RankSVM.results;
%         fname = sprintf("ELM-gaussian-%dD-C4-%d.mat", d, ntrain);
%         fname = fullfile("global_surrogate_performance", fname);
%         ELM_GAU = load(fname, "results");
%         ELM_GAU = ELM_GAU.results;
%         fname = sprintf("ELM-multiquadric-%dD-C0-%d.mat", d, ntrain);
%         fname = fullfile("global_surrogate_performance", fname);
%         ELM_MQ = load(fname, "results");
%         ELM_MQ = ELM_MQ.results;
        
        for p = 1:length(problems)%size(ELDR_SIG,1)
            r = [...
                reshape(ELDR_SIG(p, end, 1:end), 1, num_iter);...
                reshape(ELDR_GAU(p, end, 1:end), 1, num_iter);...
                reshape(ELDR_MQ(p, end, 1:end), 1, num_iter);...
                reshape(RBF(p, end, 1:end), 1, num_iter);...
                reshape(RankSVM(p, end, 1:end), 1, num_iter);...
%                 reshape(ELM_GAU(p, end, 1:end), 1, num_iter);...
%                 reshape(ELM_MQ(p, end, 1:end), 1, num_iter);...
                ];
            r = r';
            sign = repmat(["="], 1, 4); 
            %for i = 1:4
            for i = 1:2
                pval = ranksum(r(:, 2), r(:, 3+i), 'tail', 'right');
                if pval < 0.05
                    sign((i - 1) * 2 + 1) = "+";
                end
                pval = ranksum(r(:, 2), r(:, 3+i), 'tail', 'left');
                if pval < 0.05
                    sign((i - 1) * 2 + 1) = "-";
                end
                pval = ranksum(r(:, 3), r(:, 3+i), 'tail', 'right');
                if pval < 0.05
                    sign((i - 1) * 2 + 2) = "+";
                end
                pval = ranksum(r(:, 3), r(:, 3+i), 'tail', 'left');
                if pval < 0.05
                    sign((i - 1) * 2 + 2) = "-";
                end
            end
            fprintf(fp, ...
                '%s,%d,%d,%f,%f,%f,%s,%s,%f,%s,%s\n',...%,%f,%s,%s,%f,%s,%s\n',...
                problems(p), d, ntrain,...
                mean(r(:,2)), mean(r(:,3)),...
                mean(r(:,4)), sign(1), sign(2),...
                mean(r(:,5)), sign(3), sign(4));%,...
%                 mean(r(:,6)), sign(5), sign(6),...
%                 mean(r(:,7)), sign(7), sign(8)...
                %);
            labels = {'ELDR (SIG)', 'ELDR (GAU)', 'ELDR (MQ)', 'RBF', 'RankSVM'};%, 'ELM (GAU)', 'ELM (MQ)'};
            boxplot(r, 'Labels', labels);
            title(sprintf("%s %dD Ntrain=%d", problems(p), d, ntrain));
        end
        
    end
end
fclose(fp);