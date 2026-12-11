clear;
warning('off');
num_iter = 20;
problems=["Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin"];
%problem_ids = [1,7,16,19,22,24,25];
%problems = [problems, repmat("cec17_func-", 1, length(problem_ids)) + string(problem_ids)];]
problem_ids = [10, 16, 19];
%problems = [problems, repmat("cec05_func-", 1, length(problem_ids)) + string(problem_ids)];
%problems = [repmat("cec05_func-", 1, length(problem_ids)) + string(problem_ids)];
dname = "global_surrogate_performance_cec05";

%num_probs = length(problems) - 1; % extract cec17_func-19
num_probs = length(problems); % for cec05
%ds = [10, 20, 30, 50, 100];
%ds = [10, 30, 50, 100];
%ds = [10, 30, 100];
ds = [20, 100]; % for cec05
acts = ["sigmoid", "gaussian", "multiquadric"];
%acts = ["gaussian", "multiquadric"];
%acts = ["sigmoid"];
Cs = -5:5;%[-5, 0, 5];
n_test = 100;
max_L = 10;
convert_idx = @(ci, li) max_L * (ci - 1) + li;
convert_pidx = @(di, nti, pi) (di - 1) * (2 * num_probs - 1) + (nti - 1) * (num_probs - 1) + pi;
ci_li_pair = combvec(1:length(Cs), 1:max_L);
for act = acts
    pq = zeros(length(ds) * 2 * num_probs, length(Cs) * max_L, length(Cs) * max_L);
    for di = 1:length(ds)
        d = ds(di);
        ntrains = [2 * d, 5 * d];
        for nti = 1:length(ntrains)
            Ntrain = ntrains(nti);
            for pi = 1:length(problems)
                problem = problems(pi);
                pii = pi;
                if contains(problem, 'cec17_func')
                    sp = split(problem, "-");
                    problem_id = str2num(sp(2));
                    if problem_id == 19
                        continue;
                    elseif problem_id > 19
                        pii = pi - 1;
                    end
                end
                mtx_idx = convert_pidx(di, nti, pii);
                for i = 1:(length(Cs)*max_L)
                    for j = (i+1):(length(Cs)*max_L)
                        if i == j
                            continue
                        end
                        c1 = Cs(ci_li_pair(1, i));
                        l1 = ci_li_pair(2, i);
                        cl1_idx = convert_idx(ci_li_pair(1, i), l1);
                        c2 = Cs(ci_li_pair(1, j));
                        l2 = ci_li_pair(2, j);
                        cl2_idx = convert_idx(ci_li_pair(1, j), l2);
                        
                        fname = sprintf("ELDR-%s-%dD-C%d-%d.mat", act, d, c1, Ntrain);
                        fname = fullfile(dname, fname);
                        data1 = load(fname);
                        data1 = data1.results(pii, l1, :); 
                        data1 = reshape(data1, 1, num_iter);
                        fname = sprintf("ELDR-%s-%dD-C%d-%d.mat", act, d, c2, Ntrain);
                        fname = fullfile(dname, fname);
                        data2 = load(fname);
                        data2 = data2.results(pii, l2, :); data2 = reshape(data2, 1, num_iter);
                        for d1i = 1:num_iter
                            for d2i = 1:num_iter
                                if data1(d1i) > data2(d2i)
                                    pq(mtx_idx, cl1_idx, cl2_idx) = pq(mtx_idx, cl1_idx, cl2_idx) + 1;
                                else
                                    pq(mtx_idx, cl2_idx, cl1_idx) = pq(mtx_idx, cl2_idx, cl1_idx) + 1;
                                end
                            end
                        end
                    end
                end
            end
        end
        
    end
    ave_pq = pq / (num_iter * num_iter);
    paa = mean(ave_pq, 1);
    PM = sum(paa, 3) / (length(Cs) * max_L - 1);
    PM = reshape(PM, [max_L, length(Cs)]); PM = PM';
    disp(PM);
    out_name = sprintf("PerformanceMetric-%s.csv", act);
    writematrix(PM, out_name);
end