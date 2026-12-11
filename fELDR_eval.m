clear;
warning('off');
num_iter = 20;
problems=["Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin"];
ds = [20, 100];
acts = ["sigmoid", "gaussian", "multiquadric"];
C = 2^-3;
n_test = 100;
dname = "fELDR_test";
if exist(dname, 'dir')~=7
    mkdir(dname);
end
for d = ds
    Ntrains = [2*d, 5*d];
    n_test = 10*d;
    num_neurons = (1:10)*d+1;
    for Ntrain = Ntrains
        for problem = problems
            
            if contains(problem, 'cec17_func')
                fname = "cec17_func";
                sp = split(problem, "-");
                [Xmin, Xmax] = variable_domain(fname);
                problem_id = str2num(sp(2));
                fitness_fun = @(x) feval(fname, x', problem_id);
            elseif contains(problem, 'cec15_func')
                sp = split(problem, "-");
                [Xmin, Xmax] = variable_domain("cec17_func");
                problem_id = str2num(sp(2));
                fitness_fun = @(x)(cec15problems('eval',x',problem_id));
            elseif contains(problem, 'cec20_func')
                fname = "cec20_func";
                sp = split(problem, "-");
                [Xmin, Xmax] = variable_domain(fname);
                problem_id = str2num(sp(2));
                fitness_fun = @(x) feval(fname, x', problem_id);
            elseif contains(problem, 'cec05_func')
                fname = "benchmark_func";
                sp = split(problem, "-");
                problem_id = str2num(sp(2));
                [Xmin, Xmax] = variable_domain(problem_id);
                %fitness_fun = @(x) benchmark_func_(x, problem_id);
                fitness_fun = benchmark_func_mod(problem_id, d);
            else
                fname = 'FITNESS';
                [Xmin, Xmax] = variable_domain(problem);
                fitness_fun = @(x) feval(fname, x, problem);
            end
            %[Xmin, Xmax] = variable_domain(problem);
            lu = [Xmin* ones(1, d); Xmax* ones(1, d)];
            % RBF
            results_RBF_time = zeros(num_iter, 1);
            for iter = 1:num_iter
                infname = sprintf("%s-%dD-%d-%d.mat", problem, d, Ntrain, iter);
                infname = fullfile("global_train_data", infname);
                infname = convertStringsToChars(infname);
                data = load(infname);
                x_train = data.x_train;
                f_train = data.f_train;
                x_test = data.x_test;
                f_test = data.f_test;
                % real rank of test data
                [~, real_idx] = sort(f_test);
                real_rank = zeros(1, n_test);
                real_rank(real_idx) = 1:n_test;
                % Train RBF
                trainx=x_train;
                trainf=f_train;
                flag='cubic';
                tic
                [lambda, gamma]=RBF(trainx,trainf',flag);
                results_RBF_time(iter, 1) = toc;
            end
            fname = sprintf("Time-%s-%dD-%d-RBF.csv", problem, d, Ntrain);
            fname = fullfile(dname, fname);
            fname = convertStringsToChars(fname);
            writematrix(results_RBF_time, fname);
            
            % RankSVM
            results_RankSVM_time = zeros(num_iter, 1);
            for iter = 1:num_iter
                infname = sprintf("%s-%dD-%d-%d.mat", problem, d, Ntrain, iter);
                infname = fullfile("global_train_data", infname);
                infname = convertStringsToChars(infname);
                data = load(infname);
                x_train = data.x_train;
                f_train = data.f_train;
                [~, idx] = sort(f_train);
                x_train_sort = x_train(idx,:);
                x_test = data.x_test;
                f_test = data.f_test;
                [~, real_idx] = sort(f_test);
                real_rank = zeros(1, n_test);
                real_rank(real_idx) = 1:n_test;
                % Train RBF
                trainx=x_train_sort;
                %trainf=f_train;
                tic
                [ftrain_svm, ftest_svm]=GetSVMRank_FAST(trainx,x_test,size(trainx,1),size(x_test,1),d,0,floor(50000 * (d^0.5)));
                results_RankSVM_time(iter, 1) = toc;
            end
            fname = sprintf("Time-%s-%dD-%d-RankSVM.csv", problem, d, Ntrain);
            fname = fullfile(dname, fname);
            fname = convertStringsToChars(fname);
            writematrix(results_RankSVM_time, fname);
                    
            for act_i = 1:length(acts)
                act = acts(act_i);
                    
                fname = sprintf("Time-%s-%dD-%d-ELDR_%s.csv", problem, d, Ntrain, act);
                fname = fullfile(dname, fname);
                fname = convertStringsToChars(fname);
                if exist(fname, 'file') == 7
                    continue
                end
                results_ELDR_acc = zeros(num_iter, length(num_neurons));
                results_ELDR_time = zeros(num_iter, length(num_neurons));
                results_fELDR_acc = zeros(num_iter, length(num_neurons));
                results_fELDR_time = zeros(num_iter, length(num_neurons));
                results_concordance_rate = zeros(num_iter, length(num_neurons));
                for iter = 1:num_iter
                    act = acts(act_i);
                    infname = sprintf("%s-%dD-%d-%d.mat", problem, d, Ntrain, iter);
                    infname = fullfile("global_train_data", infname);
                    infname = convertStringsToChars(infname);
                    data = load(infname);
                    x_train = data.x_train;
                    f_train = data.f_train;
                    x_test = data.x_test;
                    f_test = data.f_test;
                    % real rank of test data
                    [~, real_idx] = sort(f_test);
                    real_rank = zeros(1, n_test);
                    real_rank(real_idx) = 1:n_test;
                    
                    
                    parfor i = 1:length(num_neurons)
                        L = num_neurons(i);
                        % Train ELDR
                        hx=x_train;
                        hf=f_train;
                        lb = min(hx, [], 1);
                        ub = max(hx, [], 1);
                        ELDRSurrogate = ELDR(act, d, L, C, lb, ub);
                        tStart = tic
                        [ELDRSurrogate, acc] = ELDRSurrogate.Train(hx, hf', 0.);
                        % Calculate Kendall's tau
                        results_ELDR_time(iter, i) = toc(tStart);
                        pred_idx = ELDRSurrogate.Argsort(x_test);
                        pred_rank = zeros(1, n_test);
                        pred_rank(pred_idx) = 1:n_test;
                        tau = kendall_tau(pred_rank, real_rank);
                        results_ELDR_acc(iter, i) = tau;
                        pred_ELDR = pred_idx;
                        % Train fELDR
                        fELDRSurrogate = fELDR(act, d, L, C, lb, ub);
                        fELDRSurrogate.Weights = ELDRSurrogate.Weights;
                        fELDRSurrogate.Biases = ELDRSurrogate.Biases;
                        tStart2 = tic
                        [fELDRSurrogate, acc] = fELDRSurrogate.Train(hx, hf', 0.);
                        % Calculate Kendall's tau
                        results_fELDR_time(iter, i) = toc(tStart2);
                        pred_idx = fELDRSurrogate.Argsort(x_test);
                        pred_rank = zeros(1, n_test);
                        pred_rank(pred_idx) = 1:n_test;
                        tau = kendall_tau(pred_rank, real_rank);
                        results_fELDR_acc(iter, i) = tau;
                        % concordance rate
                        results_concordance_rate(iter, i) = (sum(pred_ELDR == pred_idx)) / length(pred_ELDR);
                    end
                    
                    
                end
                
                fname = sprintf("Time-%s-%dD-%d-ELDR_%s.csv", problem, d, Ntrain, act);
                fname = fullfile(dname, fname);
                fname = convertStringsToChars(fname);
                writematrix(results_ELDR_time, fname);
                fname = sprintf("Acc-%s-%dD-%d-ELDR_%s.csv", problem, d, Ntrain, act);
                fname = fullfile(dname, fname);
                fname = convertStringsToChars(fname);
                writematrix(results_ELDR_acc, fname);
                fname = sprintf("Time-%s-%dD-%d-fELDR_%s.csv", problem, d, Ntrain, act);
                fname = fullfile(dname, fname);
                fname = convertStringsToChars(fname);
                writematrix(results_fELDR_time, fname);
                fname = sprintf("Acc-%s-%dD-%d-fELDR_%s.csv", problem, d, Ntrain, act);
                fname = fullfile(dname, fname);
                fname = convertStringsToChars(fname);
                writematrix(results_fELDR_acc, fname);
                fname = sprintf("Diff-%s-%dD-%d-fELDR_%s.csv", problem, d, Ntrain, act);
                fname = fullfile(dname, fname);
                fname = convertStringsToChars(fname);
                writematrix(results_concordance_rate, fname);
            end
        end
    end
end