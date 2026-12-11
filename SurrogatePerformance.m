%%
clear;
warning('off');
num_iter = 20;
problems=["Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin"];
%problem_ids = [1,7,16,19,22,24,25];
%problems = [problems, repmat("cec17_func-", 1, length(problem_ids)) + string(problem_ids)];
problem_ids = [10, 16, 19];
problems = [problems, repmat("cec05_func-", 1, length(problem_ids)) + string(problem_ids)];
%ds = [10, 20, 30, 50, 100];
%ds = [10, 30, 50, 100];
ds = [20, 100];
acts = ["sigmoid", "gaussian", "multiquadric"];
%acts = ["gaussian", "multiquadric"];
Cs = -5:5;%[-5, 0, 5];
n_test = 100;
dname = "global_surrogate_performance_time";
for d = ds
    %Ntrains = [5*d, 10*d];
    Ntrains = [2 * d, 5 * d];
    n_test = 10 * d;
    num_neurons = (1:10) * d + 1;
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
        for Ntrain = Ntrains
            for j = 1:num_iter
                fname = sprintf("%s-%dD-%d-%d.mat", problem, d, Ntrain, j);
                fname = fullfile("global_train_data", fname);
                if exist(fname, 'file') == 0
                    %x_train = rand(Ntrain, d) .* (lu(2,:) - lu(1,:)) + lu(1,:);
                    XRRmin = repmat(lu(1, :), Ntrain, 1);
                    XRRmax = repmat(lu(2, :), Ntrain, 1);
                    x_train = XRRmin + (XRRmax - XRRmin) .* lhsdesign(Ntrain, d);

                    f_train = zeros(1, Ntrain);
                    for ii=1:Ntrain
                        f_train(ii) = fitness_fun(x_train(ii,:));
                    end
                    x_test = rand(n_test, d) .* (lu(2,:) - lu(1,:)) + lu(1,:);
                    f_test = zeros(1, n_test);
                    for ii=1:n_test
                        f_test(ii) = fitness_fun(x_test(ii,:));
                    end
                    save(fname, 'x_train', 'f_train', 'x_test', 'f_test');
                end
            end
        end
    end
    
    for Ntrain = Ntrains
        for act = acts
            for C = Cs
                num_prob = length(problems);
                num_neus = length(num_neurons);
                results = zeros(num_prob, num_neus, num_iter);
                results_times = zeros(num_prob, num_neus, num_iter);
                %pairs = combvec(1:length(problems), 1:length(num_neurons));
                fname = sprintf("ELDR-%s-%dD-C%d-%d.mat", act, d, C, Ntrain);
                fname = fullfile(dname, fname);
                fname_time = sprintf("ELDR-%s-%dD-C%d-%d_time.mat", act, d, C, Ntrain);
                fname_time = fullfile(dname, fname_time);
                disp(fname);
                if exist(fname, 'file') == 0
                    parfor iter = 1:num_iter
                        for row = 1:num_prob
                            for col = 1:num_neus
                                problem = problems(row);
                                num_neuron = num_neurons(col);
                                infname = sprintf("%s-%dD-%d-%d.mat", problem, d, Ntrain, iter);
                                infname = fullfile("global_train_data", infname);
                                infname = convertStringsToChars(infname);
                                data = load(infname);
                                x_train = data.x_train;
                                f_train = data.f_train;
                                x_test = data.x_test;
                                f_test = data.f_test;
                                [~, real_idx] = sort(f_test);
                                real_rank = zeros(1, n_test);
                                real_rank(real_idx) = 1:n_test;
                                % Train ELDR
                                hx=x_train;
                                hf=f_train;
                                lb = min(hx, [], 1);
                                ub = max(hx, [], 1);
                                tic
                                ELDRSurrogate = ELDR(act, d, num_neuron, 2^C, lb, ub);
                                [ELDRSurrogate, acc] = ELDRSurrogate.Train(hx, hf', 0.);
                                % Calculate Kendall's tau
                                results_times(row, col, iter) = toc;
                                pred_idx = ELDRSurrogate.Argsort(x_test);
                                pred_rank = zeros(1, n_test);
                                pred_rank(pred_idx) = 1:n_test;
                                tau = kendall_tau(pred_rank, real_rank);
                                results(row, col, iter) = tau;
                            end
                        end
                        %results(row, col) = res;
                    end
                    
                    save(fname, 'results');
                    save(fname_time, 'results_times');
                end
            end
        end
        % RBF
        results = zeros(num_prob, 1, num_iter);
        results_times = zeros(num_prob, 1, num_iter);
        fname = sprintf("RBFS-%dD-%d.mat", d, Ntrain);
        fname = fullfile(dname, fname);
        fname_time = sprintf("RBFS-%dD-%d_time.mat", d, Ntrain);
        fname_time = fullfile(dname, fname_time);
        disp(fname);
        if exist(fname, 'file') == 0
            parfor iter = 1:num_iter
                for row = 1:num_prob
                    problem = problems(row);
                    %num_neuron = num_neurons(col);
                    fname = sprintf("%s-%dD-%d-%d.mat", problem, d, Ntrain, iter);
                    fname = fullfile("global_train_data", fname);
                    fname = convertStringsToChars(fname);
                    data = load(fname);
                    x_train = data.x_train;
                    f_train = data.f_train;
                    x_test = data.x_test;
                    f_test = data.f_test;
                    [~, real_idx] = sort(f_test);
                    real_rank = zeros(1, n_test);
                    real_rank(real_idx) = 1:n_test;
                    % Train RBF
                    trainx=x_train;
                    trainf=f_train;
                    flag='cubic';
                    tic
                    [lambda, gamma]=RBF(trainx,trainf',flag);
                    results_times(row, 1, iter) = toc;
                    FUN=@(x) RBF_eval(x,trainx,lambda,gamma,flag);
                    % Calculate Kendall's tau
                    pred_f = FUN(x_test);
                    [~, pred_idx] = sort(pred_f);
                    pred_rank = zeros(1, n_test);
                    pred_rank(pred_idx) = 1:n_test;
                    tau = kendall_tau(pred_rank, real_rank);
                    results(row, 1, iter) = tau;
                end
                %results(row, col) = res;
            end
            
            save(fname, 'results');
            save(fname_time, 'results_times');
        end
        % RankSVM
        results = zeros(num_prob, 1, num_iter);
        results_times = zeros(num_prob, 1, num_iter);
        fname = sprintf("RankSVM-%dD-%d.mat", d, Ntrain);
        fname = fullfile(dname, fname);
        fname_time = sprintf("RankSVM-%dD-%d_time.mat", d, Ntrain);
        fname_time = fullfile(dname, fname_time);
        disp(fname);
        if exist(fname, 'file') == 0
            parfor iter = 1:num_iter
                for row = 1:num_prob
                    problem = problems(row);
                    %num_neuron = num_neurons(col);
                    fname = sprintf("%s-%dD-%d-%d.mat", problem, d, Ntrain, iter);
                    fname = fullfile("global_train_data", fname);
                    fname = convertStringsToChars(fname);
                    data = load(fname);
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
                    results_times(row, 1, iter) = toc;
                    % Calculate Kendall's tau
                    [~, pred_idx] = sort(-ftest_svm);
                    pred_rank = zeros(1, n_test);
                    pred_rank(pred_idx) = 1:n_test;
                    tau = kendall_tau(pred_rank, real_rank);
                    results(row, 1, iter) = tau;
                end
                %results(row, col) = res;
            end
            
            save(fname, 'results');
            save(fname_time, 'results_times');
        end
        % ELM
%         results = zeros(num_prob, 1, num_iter);
%         for act = acts
%             for C = Cs
%                 num_prob = length(problems);
%                 num_neus = length(num_neurons);
%                 results = zeros(num_prob, num_neus, num_iter);
%                 %pairs = combvec(1:length(problems), 1:length(num_neurons));
%                 fname = sprintf("ELM-%s-%dD-C%d-%d.mat", act, d, C, Ntrain);
%                 fname = fullfile("global_surrogate_performance", fname);
%                 disp(fname);
%                 if exist(fname, 'file') == 0
%                     parfor iter = 1:num_iter
%                         for row = 1:num_prob
%                             for col = 1:num_neus
%                                 problem = problems(row);
%                                 num_neuron = num_neurons(col);
%                                 infname = sprintf("%s-%dD-%d-%d.mat", problem, d, Ntrain, iter);
%                                 infname = fullfile("global_train_data", infname);
%                                 infname = convertStringsToChars(infname);
%                                 data = load(infname);
%                                 x_train = data.x_train;
%                                 f_train = data.f_train;
%                                 x_test = data.x_test;
%                                 f_test = data.f_test;
%                                 [~, real_idx] = sort(f_test);
%                                 real_rank = zeros(1, n_test);
%                                 real_rank(real_idx) = 1:n_test;
%                                 % Train ELDR
%                                 hx=x_train;
%                                 hf=f_train;
%                                 lb = min(hx, [], 1);
%                                 ub = max(hx, [], 1);
%                                 ELMSurrogate = ELM(act, d, num_neuron, 2^C, lb, ub);
%                                 [ELMSurrogate, acc] = ELMSurrogate.Train(hx, hf', 0.);
%                                 % Calculate Kendall's tau
%                                 pred_idx = ELMSurrogate.Argsort(x_test);
%                                 pred_rank = zeros(1, n_test);
%                                 pred_rank(pred_idx) = 1:n_test;
%                                 tau = kendall_tau(pred_rank, real_rank);
%                                 results(row, col, iter) = tau;
%                             end
%                         end
%                         %results(row, col) = res;
%                     end
%                     
%                     save(fname, 'results');
%                 end
%             end
%         end
        
        for pi = 1:length(problems)
            problem=problems(pi);
            %means = zeros(2*length(acts)*length(Cs)+2, length(num_neurons));
            %stds = zeros(2*length(acts)*length(Cs)+2, length(num_neurons));
            means = zeros(length(acts)*length(Cs)+2, length(num_neurons));
            stds = zeros(length(acts)*length(Cs)+2, length(num_neurons));
            % ELDR
            for ai = 1:length(acts)
                for ci = 1:length(Cs)
                    act = acts(ai);
                    C = Cs(ci);
                    fname = sprintf("ELDR-%s-%dD-C%d-%d.mat", act, d, C, Ntrain);
                    fname = fullfile(dname, fname);
                    data = load(fname);
                    results = data.results;
                    mean_ = mean(results(pi,:,:), 3);
                    means(length(Cs) * (ai-1) + ci,:) = mean_;
                    std_ = std(results(pi,:,:), 0, 3);
                    stds(length(Cs) * (ai-1) + ci,:) = std_;
                end
            end
            % RBF
            fname = sprintf("RBFS-%dD-%d.mat", d, Ntrain);
            fname = fullfile(dname, fname);
            data = load(fname);
            results = data.results;
            mean_ = mean(results(pi,:,:), 3);
            means(length(acts)*length(Cs)+1,:) = mean_;
            std_ = std(results(pi,:,:), 0, 3);
            stds(length(acts)*length(Cs)+1,:) = std_;
            % RankSVM
            fname = sprintf("RankSVM-%dD-%d.mat", d, Ntrain);
            fname = fullfile(dname, fname);
            data = load(fname);
            results = data.results;
            mean_ = mean(results(pi,:,:), 3);
            means(length(acts)*length(Cs)+2,:) = mean_;
            std_ = std(results(pi,:,:), 0, 3);
            stds(length(acts)*length(Cs)+2,:) = std_;
            % ELM
%             for ai = 1:length(acts)
%                 for ci = 1:length(Cs)
%                     act = acts(ai);
%                     C = Cs(ci);
%                     fname = sprintf("ELM-%s-%dD-C%d-%d.mat", act, d, C, Ntrain);
%                     fname = fullfile("global_surrogate_performance", fname);
%                     data = load(fname);
%                     results = data.results;
%                     mean_ = mean(results(pi,:,:), 3);
%                     means(length(acts)*length(Cs)+2+length(Cs) * (ai-1) + ci,:) = mean_;
%                     std_ = std(results(pi,:,:), 0, 3);
%                     stds(length(acts)*length(Cs)+2+length(Cs) * (ai-1) + ci,:) = std_;
%                 end
%             end
            out_name = sprintf("Accuracy-%s-%dD-%d.csv", problem, d, Ntrain);
            out_name = convertStringsToChars(fullfile("Time-global", out_name));
            writematrix(means, out_name);
            %p = errorbar((ones(size(means, 1), 1) * reshape(num_neurons, 1, length(num_neurons)))', means', stds');
            p = plot(num_neurons, means);
            markers = ["o", "s", "^", "v", "<", ">", "p", "h", "+", "x", "d"];
            colors = ["r", "g", "b", "m"];
            act_name = ["SIG", "GAU", "MQ"];%, "RBF"];
            legends = [];
            for ai = 1:length(acts)
                minc = Cs(1);
                minl = 1;
                for ci = 1:length(Cs)
                    an = "SIG";
                    mk = markers(mod(ci, length(markers)) + 1);
                    cl = colors(1);
                    if acts(ai) == "multiquadric"
                        an = "MQ";
                        cl = colors(3);
                    elseif acts(ai) == "gaussian"
                        an = "GAU";
                        cl = colors(2);
                    elseif acts(ai) == "rbf";
                        an = "RBF";
                        cl = colors(4);
                    end
                    ii = length(Cs)*(ai-1)+ci;
                    p(ii).Marker = mk;%markers(ci);
                    p(ii).MarkerFaceColor = cl;%colors(ai);
                    p(ii).Color = cl;%colors(ai);
                    
                    legends = [legends, sprintf("ELDR-%s-$2^{%d}$", an, Cs(ci))];
                end
            end
%                         for ai = 1:length(acts)
%                 minc = Cs(1);
%                 minl = 1;
%                 for ci = 1:length(Cs)
%                     an = "SIG";
%                     mk = markers(mod(ci, length(markers)) + 1);
%                     cl = colors(1);
%                     if acts(ai) == "multiquadric"
%                         an = "MQ";
%                         cl = colors(3);
%                     elseif acts(ai) == "gaussian"
%                         an = "GAU";
%                         cl = colors(2);
%                     elseif acts(ai) == "rbf";
%                         an = "RBF";
%                         cl = colors(4);
%                     end
%                     ii = length(acts)*length(Cs)+2+length(Cs)*(ai-1)+ci;
%                     p(ii).Marker = mk;%markers(ci);
%                     p(ii).MarkerFaceColor = cl;%colors(ai);
%                     p(ii).LineStyle = ":";%colors(ai);
%                     p(ii).Color = cl;%colors(ai);
%                     
%                     legends = [legends, sprintf("ELM-%s-$2^{%d}$", an, Cs(ci))];
%                 end
%             end
            p(length(acts)*length(Cs)+1).Color = "black";
            p(length(acts)*length(Cs)+1).LineStyle = "--";
            p(length(acts)*length(Cs)+2).Color = [0.25, 0.25, 0.25];
            p(length(acts)*length(Cs)+2).LineStyle = "-.";
            h = get(gca, 'Children');
            %hg = findobj(h, 'type', 'errorbar', 'Color', [0.25, 0.25, 0.25]);
            hg = findobj(h, 'type', 'Line', 'Color', [0.25, 0.25, 0.25]);
            ind = (h == hg);
            newh = [h(~ind); h(ind)];
            set(gca, 'children', newh);
            
            h = get(gca, 'Children');
            %hg = findobj(h, 'type', 'errorbar', 'Color', 'black');
            hg = findobj(h, 'type', 'Line', 'Color', 'black');
            ind = (h == hg);
            newh = [h(~ind); h(ind)];
            set(gca, 'children', newh);
            
            grid on
            xlabel("$L$",'Interpreter','latex');
            ylabel("Kendall's $\tau$",'Interpreter','latex');
            legends = ["RBF", "RankSVM", legends];
            lgd = legend(legends, "Location", "eastoutside",'Interpreter','latex');
            lgd.NumColumns = 2;
            t = sprintf("%s-%dD-%d.png", problem, d, Ntrain);
            title(t);
            out_name = fullfile("global_plot", t);
            disp(out_name);
            fig = gcf;
            fig.PaperUnits = 'inches';
            fig.PaperPosition = [0, 0, 10, 10];
            saveas(gcf, out_name);
        end
        
        for pi = 1:length(problems)
            problem=problems(pi);
            %means = zeros(2*length(acts)*length(Cs)+2, length(num_neurons));
            %stds = zeros(2*length(acts)*length(Cs)+2, length(num_neurons));
            means = zeros(length(acts)*length(Cs)+2, length(num_neurons));
            stds = zeros(length(acts)*length(Cs)+2, length(num_neurons));
            % ELDR
            for ai = 1:length(acts)
                for ci = 1:length(Cs)
                    act = acts(ai);
                    C = Cs(ci);
                    fname = sprintf("ELDR-%s-%dD-C%d-%d_time.mat", act, d, C, Ntrain);
                    fname = fullfile(dname, fname);
                    data = load(fname);
                    results = data.results_times;
                    mean_ = mean(results(pi,:,:), 3);
                    means(length(Cs) * (ai-1) + ci,:) = mean_;
                    std_ = std(results(pi,:,:), 0, 3);
                    stds(length(Cs) * (ai-1) + ci,:) = std_;
                end
            end
            % RBF
            fname = sprintf("RBFS-%dD-%d_time.mat", d, Ntrain);
            fname = fullfile(dname, fname);
            data = load(fname);
            results = data.results_times;
            mean_ = mean(results(pi,:,:), 3);
            means(length(acts)*length(Cs)+1,:) = mean_;
            std_ = std(results(pi,:,:), 0, 3);
            stds(length(acts)*length(Cs)+1,:) = std_;
            % RankSVM
            fname = sprintf("RankSVM-%dD-%d_time.mat", d, Ntrain);
            fname = fullfile(dname, fname);
            data = load(fname);
            results = data.results_times;
            mean_ = mean(results(pi,:,:), 3);
            means(length(acts)*length(Cs)+2,:) = mean_;
            std_ = std(results(pi,:,:), 0, 3);
            stds(length(acts)*length(Cs)+2,:) = std_;
            % ELM
%             for ai = 1:length(acts)
%                 for ci = 1:length(Cs)
%                     act = acts(ai);
%                     C = Cs(ci);
%                     fname = sprintf("ELM-%s-%dD-C%d-%d.mat", act, d, C, Ntrain);
%                     fname = fullfile("global_surrogate_performance", fname);
%                     data = load(fname);
%                     results = data.results;
%                     mean_ = mean(results(pi,:,:), 3);
%                     means(length(acts)*length(Cs)+2+length(Cs) * (ai-1) + ci,:) = mean_;
%                     std_ = std(results(pi,:,:), 0, 3);
%                     stds(length(acts)*length(Cs)+2+length(Cs) * (ai-1) + ci,:) = std_;
%                 end
%             end
            out_name = sprintf("Time-%s-%dD-%d.csv", problem, d, Ntrain);
            out_name = convertStringsToChars(fullfile("Time-global", out_name));
            writematrix(means, out_name);
            %p = errorbar((ones(size(means, 1), 1) * reshape(num_neurons, 1, length(num_neurons)))', means', stds');
            p = plot(num_neurons, means);
            markers = ["o", "s", "^", "v", "<", ">", "p", "h", "+", "x", "d"];
            colors = ["r", "g", "b", "m"];
            act_name = ["SIG", "GAU", "MQ"];%, "RBF"];
            legends = [];
            for ai = 1:length(acts)
                minc = Cs(1);
                minl = 1;
                for ci = 1:length(Cs)
                    an = "SIG";
                    mk = markers(mod(ci, length(markers)) + 1);
                    cl = colors(1);
                    if acts(ai) == "multiquadric"
                        an = "MQ";
                        cl = colors(3);
                    elseif acts(ai) == "gaussian"
                        an = "GAU";
                        cl = colors(2);
                    elseif acts(ai) == "rbf";
                        an = "RBF";
                        cl = colors(4);
                    end
                    ii = length(Cs)*(ai-1)+ci;
                    p(ii).Marker = mk;%markers(ci);
                    p(ii).MarkerFaceColor = cl;%colors(ai);
                    p(ii).Color = cl;%colors(ai);
                    
                    legends = [legends, sprintf("ELDR-%s-$2^{%d}$", an, Cs(ci))];
                end
            end
%                         for ai = 1:length(acts)
%                 minc = Cs(1);
%                 minl = 1;
%                 for ci = 1:length(Cs)
%                     an = "SIG";
%                     mk = markers(mod(ci, length(markers)) + 1);
%                     cl = colors(1);
%                     if acts(ai) == "multiquadric"
%                         an = "MQ";
%                         cl = colors(3);
%                     elseif acts(ai) == "gaussian"
%                         an = "GAU";
%                         cl = colors(2);
%                     elseif acts(ai) == "rbf";
%                         an = "RBF";
%                         cl = colors(4);
%                     end
%                     ii = length(acts)*length(Cs)+2+length(Cs)*(ai-1)+ci;
%                     p(ii).Marker = mk;%markers(ci);
%                     p(ii).MarkerFaceColor = cl;%colors(ai);
%                     p(ii).LineStyle = ":";%colors(ai);
%                     p(ii).Color = cl;%colors(ai);
%                     
%                     legends = [legends, sprintf("ELM-%s-$2^{%d}$", an, Cs(ci))];
%                 end
%             end
            p(length(acts)*length(Cs)+1).Color = "black";
            p(length(acts)*length(Cs)+1).LineStyle = "--";
            p(length(acts)*length(Cs)+2).Color = [0.25, 0.25, 0.25];
            p(length(acts)*length(Cs)+2).LineStyle = "-.";
            h = get(gca, 'Children');
            %hg = findobj(h, 'type', 'errorbar', 'Color', [0.25, 0.25, 0.25]);
            hg = findobj(h, 'type', 'Line', 'Color', [0.25, 0.25, 0.25]);
            ind = (h == hg);
            newh = [h(~ind); h(ind)];
            set(gca, 'children', newh);
            
            h = get(gca, 'Children');
            %hg = findobj(h, 'type', 'errorbar', 'Color', 'black');
            hg = findobj(h, 'type', 'Line', 'Color', 'black');
            ind = (h == hg);
            newh = [h(~ind); h(ind)];
            set(gca, 'children', newh);
            
            grid on
            xlabel("$L$",'Interpreter','latex');
            ylabel("Kendall's $\tau$",'Interpreter','latex');
            legends = ["RBF", "RankSVM", legends];
            lgd = legend(legends, "Location", "eastoutside",'Interpreter','latex');
            lgd.NumColumns = 2;
            t = sprintf("%s-%dD-%d.png", problem, d, Ntrain);
            title(t);
            out_name = fullfile("global_plot", t);
            disp(out_name);
            fig = gcf;
            fig.PaperUnits = 'inches';
            fig.PaperPosition = [0, 0, 10, 10];
            saveas(gcf, out_name);
        end
    end
end