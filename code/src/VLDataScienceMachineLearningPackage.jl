# =============================================================================
# CHEME 5800 | VLDataScienceMachineLearningPackage.jl: the module file
# =============================================================================
# This is the top file of the course package. Each notebook loads the package
# with `using VLDataScienceMachineLearningPackage`, and Julia then runs this file.
# The file does four things, in order:
#
#   1. It sets the paths to the package source folder and its data folder.
#   2. It loads the external Julia packages that the course code uses (`using`).
#   3. It reads in the course code, one file per topic (`include`).
#   4. It lists the names that a notebook can use directly (`export`).
#
# A name that is not exported can still be reached with the package name in
# front of it, e.g., VLDataScienceMachineLearningPackage._build(...).
# =============================================================================
module VLDataScienceMachineLearningPackage # everything up to the matching `end` belongs to this package

# ----------------------------------------------------------------------------------------------- #
# Paths (single definition for the merged package; see Decision 5 of the merge plan) -
# We define the two paths once here, and the files below use them to find the data files.
# pathof(@__MODULE__) is the full path of this file; dirname(...) keeps only its folder -
const _PATH_TO_SRC = dirname(pathof(@__MODULE__)); # the folder that holds this file (code/src)
const _PATH_TO_DATA = joinpath(_PATH_TO_SRC, "data"); # the data folder inside it (code/src/data)

# load external packages -
# `using PackageName` loads a package and makes its exported names available in this file -
using CSV # reads comma-separated (.csv) files; the dataset loaders in Files.jl use CSV.read(...)
using DataFrames # the DataFrame table type that the dataset loaders return
using FileIO # the general load(...) function for data files and image files (Files.jl)
using JLD2 # reads .jld2 files, a Julia data format (the stock-market dataset in Files.jl)
using JSON # reads .json files (the English word list in Files.jl)
using DataStructures # Queue and PriorityQueue for graph searches (Graphs.jl), CircularBuffer (Hopfield.jl)
using Distributions # the Categorical distribution, for random draws with given probabilities
import Distributions: sample # Boltzmann.jl adds methods to this sample function, the one StatsBase exports
using LinearAlgebra # norm, dot, diag, Diagonal, and qr for vector and matrix work
using Statistics # mean, for the average reward in regret(...) (Bandit.jl)
using JuMP # the optimization modeling language: Model, @variable, @objective, optimize! (Solvers.jl)
using GLPK # the GLPK linear-programming solver that JuMP calls
using ColorVectorSpace # arithmetic on colors; also the outer-product operator ⊗ (Hopfield build in Factory.jl)
using Colors # color types such as Gray, the pixel type of the handwritten-digit images
using Images # image-processing tools for arrays of pixels
using ImageIO # lets FileIO's load(...) read image files
using NNlib # the softmax function (the modern Hopfield network in Hopfield.jl)
using Distances # distance functions between vectors: hamming(...), which counts the entries that differ, in Hopfield.jl
using Optim # NelderMead, Fminbox, and optimize, for the minimization in indifference(...) (Indifference.jl)
using TOML # reads TOML config files: TOML.parsefile(...) in the gene network build(...) (Factory.jl)
using Random # seeded random numbers (Xoshiro), rand, and shuffle for the social-graph market (SocialMarket.jl)
import ChainRulesCore # the gradient rule of causal_convolution(...), so Zygote need not differentiate its loops (DiagonalStateSpace.jl)

# load my codes - order matters: types before factories before compute/solve routines -
# Types.jl comes first, after StacksQueues.jl: the other files use its type names in their function
# signatures, and Julia must know a type before a signature can name it. StacksQueues.jl uses no other
# file, and it comes before Types.jl because the market of week 16 keeps its orders in a MyQueue.
# Each file below then adds the functions of one course topic -
include("RandomOrder.jl"); # random_order: a random order that is the same in every Julia version (CHEME 5820 weeks 1 to 15)
include("StacksQueues.jl"); # MyStack, MyQueue, and isbalanced (week 3, L3b)
include("Types.jl"); # all abstract types (families) and data types of the package
include("Factory.jl"); # the build(...) methods that create and fill those types
include("Files.jl"); # dataset loaders (My...Dataset) and the edge-file readers MyGraphEdgeModels and MyConstrainedGraphEdgeModels
include("Compute.jl"); # tokenize, log_growth_matrix (L10b), and the Markov word generator functions (L11b)
include("TextRepresentation.jl"); # codepoint_hex: Unicode code points of characters (week 2, L2c)
include("GraphRepresentation.jl"); # edge lists, adjacency lists, and adjacency matrices (week 4, L4a)
include("ShortestPathAlgorithms.jl"); # WeightedEdge, dijkstra, and bellman_ford (week 4, L4c)
include("FlowValidation.jl"); # build a flow network from an edge file and check a flow (week 5, L5a)
include("LinearPrograms.jl"); # the fruit-allocation linear program (week 5, L5c)
include("FluxBalance.jl"); # flux balance analysis (week 6, L6b)
include("Recursion.jl"); # iterative and recursive Fibonacci functions (weeks 2 and 3)
include("Graphs.jl"); # children, weight, walk, findshortestpath, and maximumflow (weeks 4 and 5)
include("Solvers.jl"); # solve(...) for iterative linear solvers (week 6) and for linear programs (week 5)
include("Eigen.jl"); # qriteration and poweriteration: eigenvalues and eigenvectors
include("SocialMarket.jl"); # Wolfram rules, social graphs, queues, and a dealer: the market of week 16, L16a
include("GeneNetworks.jl"); # gene network models built from TOML config files (week 14, L14a)
include("FixedStepMethods.jl"); # advance and integrate: explicit Euler and RK4 for ODEs (week 15, L15a)
include("StructuredStateSpace.jl"); # legs, rollout, and fit_readout!: HiPPO-LegS state space models (week 15, L15c)
include("DiagonalStateSpace.jl"); # diagonal state space (S4) layers and models that learn A, B, C, and Δ (CHEME 5820 weeks 13 to 16)
include("Binary.jl"); # learn, classify, and confusion for binary classifiers (week 9)
include("MDP.jl"); # Markov decision process functions and value iteration (weeks 11 and 12)
include("Bandit.jl"); # solve(...) for multi-armed bandits and regret (week 10)
include("Online.jl"); # play(...) for the weighted majority algorithm (week 10, L10b) and zero-sum games
include("QLearning.jl"); # solve(...) for the Q-learning agent (week 12)
include("Hopfield.jl"); # recover(...) for Hopfield networks (CHEME 5820 weeks 5 and 6)
include("Boltzmann.jl"); # sample(...) and learn(...) for Boltzmann machines (CHEME 5820 weeks 6 and 7)
include(joinpath("HockinMannModel", "HockinMannModel.jl")); # the Hockin–Mann coagulation model, a submodule (CHEME 5820 week 12)
include("FedBatchBioreactor.jl"); # the fed-batch CHO bioreactor simulator, a submodule (CHEME 5820 weeks 13 to 16)
include("ChyllaHaaseReactor.jl"); # the Chylla-Haase polymerization reactor simulator, a submodule (CHEME 5820 weeks 13 to 16)
include("Indifference.jl"); # evaluate and indifference for linear utility functions
include("CheckIn.jl"); # checkin_case: picks one case of a lab's data from the session code (lab check-ins)
include("KMeans.jl"); # cluster(...): naive K-means clustering (CHEME 5820 weeks 1 and 2)
include("Softmax.jl"); # softmax regression: build, learn, logits, and classify (CHEME 5820 week 3)
# ----------------------------------------------------------------------------------------------- #

# Exports. `export name` lets a notebook write `name` instead of
# `VLDataScienceMachineLearningPackage.name`. The groups below follow the course topics -

# export data loading functions -
# Datasets: each function reads a data file and returns it ready to use -
export MyStringDecodeChallengeDataset; # the String Decode Challenge puzzle data: two test sets and a production set
export MyCommonSurnameDataset; # common surnames by country, as a DataFrame
export MyCommonForenameDataset; # common first names by country, as a DataFrame
export MyTrainingMarketDataSet; # the variables stored in the stock-price JLD2 file, as a Dict (the source of the L10b data; the file is not in this repository)
export MyKaggleHousingPricesDataset; # house sale prices, as a DataFrame (weeks 7 and 8, L7d and L8d)
export MyBanknoteAuthenticationDataset; # genuine and forged banknote measurements, as a DataFrame (week 9)
export MyEnglishLanguageVocabularyModel; # English words grouped by first letter (week 11, L11b)
export MyMNISTHandwrittenDigitImageDataset; # images of handwritten digits 0 to 9
export MyKaggleCustomerSpendingDataset; # mall customers, as a DataFrame (CHEME 5820 L1c, L2a)
export MyHeartDiseaseClinicalDataset; # heart failure clinical records, as a DataFrame (CHEME 5820 L1d, L2d)
export MyQSARBiodegradationDataset; # chemical descriptors and biodegradability, as a DataFrame (CHEME 5820 L5b)
export MyUSPSHandwrittenDigitImageDataset; # USPS handwritten digits from a week file (CHEME 5820 L5d, L7b)
export MyUncorreleatedBlackAndWhiteImageDataset; # 100 uncorrelated black-and-white images (CHEME 5820 L5c)

# types -
# Abstract types -
# Families of types (see the header of Types.jl): a function written for a family accepts every member -
export AbstractTextRecordModel; # text: one record
export AbstractTextDocumentCorpusModel; # text: a collection of records
export AbstractPriceTreeModel; # price trees (no type belongs to this family yet)
export AbstractGraphModel; # graphs (weeks 4 and 5)
export AbstractGraphNodeModel; # graph nodes
export AbstractGraphEdgeModel; # graph edges
export AbstractGraphSearchAlgorithm; # shortest-path algorithm tags (week 4)
export AbstractGraphFlowAlgorithm; # maximum-flow algorithm tags (week 5)
export AbstractGraphTraversalAlgorithm; # traversal algorithm tags
export AbstractLinearSolverAlgorithm; # iterative linear solver tags (week 6)
export AbstractFixedStepAlgorithm; # fixed-step ODE method tags (week 15)
export AbstractClassificationAlgorithm; # binary classifiers (week 9)
export AbstractLinearProgrammingProblemType; # linear programs (week 5)
export AbstractProcessModel; # Markov decision processes (weeks 11 and 12)
export AbstractWorldModel; # grid worlds (weeks 11 and 12)
export AbstractBanditAlgorithmModel; # multi-armed bandit algorithms (week 10)
export AbstractOnlineLearningModel; # online learning models (weeks 10 and 12)
export AbstractBanditProblemContextModel; # context data for bandit problems
export AbstractlHopfieldNetworkModel; # Hopfield networks (the name has an extra "l")
export AbstractUtilityFunctionType; # utility functions

# Concrete types -
# Linear programming (week 5, L5c) -
export MyLinearProgrammingProblemModel;
# Classification (week 9) -
export MyPerceptronClassificationModel, MyLogisticRegressionClassificationModel;
# Classification and clustering (CHEME 5820 weeks 1 to 4) -
export MyKNNClassificationModel, MyWeightedKernelizedKNNClassificationModel; # K-nearest neighbors (CHEME 5820 week 5)
export MySoftmaxRegressionClassificationModel; # softmax regression (week 3)
export MyAbstractUnsupervisedClusteringAlgorithm, MyNaiveKMeansClusteringAlgorithm; # K-means (weeks 1 and 2)
export random_order; # the numbers 1 to n in a random order, for training and test splits (CHEME 5820 weeks 1 to 15)
export cluster; # group the rows of a data matrix with K-means
export cluster_with_restarts; # K-means from several starts on data points, keeping the lowest energy
export logits; # the class scores of a softmax regression model
# Text records (no course notebook uses these) -
export MySarcasmRecordModel;
export MySarcasmRecordCorpusModel;
# Two dataset functions again; they are already exported above, and a second export does no harm -
export MyEnglishLanguageVocabularyModel;
export MyMNISTHandwrittenDigitImageDataset;

# Graphs (weeks 4 and 5): node, edge, and graph types, plus the edge-file readers MyGraphEdgeModels and MyConstrainedGraphEdgeModels (functions in Files.jl) -
export MyGraphNodeModel, MyGraphEdgeModel, MyGraphEdgeModels, MySimpleDirectedGraphModel, MySimpleUndirectedGraphModel, MyDirectedBipartiteGraphModel, MyConstrainedGraphEdgeModel, MyConstrainedGraphEdgeModels;
export DepthFirstSearchAlgorithm, BreadthFirstSearchAlgorithm; # traversal tags for walk(...)
export DijkstraAlgorithm, BellmanFordAlgorithm, FordFulkersonAlgorithm, EdmondsKarpAlgorithm # shortest-path tags (week 4) and maximum-flow tags (week 5)
# Iterative linear solvers (week 6) -
export JacobiMethod, GaussSeidelMethod, SuccessiveOverRelaxationMethod;
# Markov decision processes (weeks 11 and 12) -
export MyValueIterationModel, MyValueFunctionPolicy;
export MyRectangularGridWorldModel, MyMDPProblemModel;
# Multi-armed bandits (week 10) -
export MyExploreFirstAlgorithmModel, MyEpsilonGreedyAlgorithmModel, MyUCB1AlgorithmModel;
# Online learning: the weighted majority algorithm (week 10, L10b) and zero-sum games -
export MyBinaryWeightedMajorityAlgorithmModel, MyTwoPersonZeroSumGameModel;
# A bandit over yes/no shopping choices and its context data (no course notebook uses these) -
export MyBinaryVectorArmsEpsilonGreedyAlgorithmModel, MyConsumerChoiceBanditContextModel;
# Q-learning (week 12) -
export MyQLearningAgentModel;
# Utility functions (no course notebook uses this) -
export VLLinearUtilityFunction;

# Hopfield Network types -
# Hopfield networks (CHEME 5820 weeks 5 and 6) -
export MyClassicalHopfieldNetworkModel;
export MyModernHopfieldNetworkModel;

# Boltzmann machines (CHEME 5820 weeks 6 and 7) -
export AbstractBoltzmannMachineModel; # the family of Boltzmann machines
export MySimpleBoltzmannMachineModel; # a Boltzmann machine whose units all connect
export MyRestrictedBoltzmannMachineModel; # a restricted Boltzmann machine
export MyRBMFeedForwardPassModel, MyRBMFeedbackPassModel; # tags for one pass of a restricted Boltzmann machine

# methods -
# Functions used across several topics -
export tokenize; # text: turn a string into a vector of integer token codes (Compute.jl)
export build; # every topic: create and fill a model, build(Type, (...)) (Factory.jl)
# Graphs (weeks 4 and 5, Graphs.jl) -
export children; # the children of a node
export weight; # the weight of an edge
export walk; # visit the nodes in breadth-first or depth-first order
export findshortestpath; # shortest paths from a start node (week 4, L4d)
export maximumflow; # the maximum flow from a source to a sink (week 5)
# Solvers, eigenvalues, and stock growth -
export solve; # one name, many methods: linear programs, iterative linear solvers, bandits, value iteration, and Q-learning
export qriteration; # eigenvalues and eigenvectors by QR iteration (Eigen.jl)
export poweriteration; # the dominant eigenvalue and eigenvector by power iteration (Eigen.jl)
export log_growth_matrix; # log growth rates of stock prices (Compute.jl; week 10, L10b)
# Gene networks (week 14, L14a, GeneNetworks.jl) -
export MyGeneNetworkModel, MyGeneModel, MyControlStateModel, MyBoundRegulatorModel, MyInputScheduleModel; # the network types (Types.jl)
export motif_path; # the path of a motif config file in data/motifs
export set_input!, input_value; # the piecewise-constant inducer schedules
export bound_fraction, control, transcription_control, translation_control; # the Boltzmann (active-state) controls
export transcription_rate, translation_rate; # the kinetic limits of CHEME 5450 (L6b)
export balances!; # the mRNA and protein balances, in the form ODEProblem(...) expects
export equations; # the balances and controls of a network, as text
export jacobian, input_jacobian, steady_state; # linearization about a steady state
export discretize; # the bilinear or zero-order hold discretization of ẋ = A x + B u
# Fixed-step ODE methods (week 15, L15a, FixedStepMethods.jl) -
export ExplicitEulerMethod, RungeKutta4Method; # the method tags (Types.jl)
export advance; # one explicit Euler or RK4 step of dx/dt = f(x, p, t)
export integrate; # a run of steps from t_start to t_final
# Structured state space models (week 15, L15c, StructuredStateSpace.jl) -
export MyMimoLegSHippoModel; # the model type (Types.jl); build(...) is in Factory.jl
export legs; # the continuous HiPPO-LegS state and input matrices, one block per input channel
export rollout; # the hidden states of a model for an input sequence
export fit_readout!; # the ridge regression fit of the readout C

# Diagonal structured state space (S4) models (CHEME 5820 weeks 13 to 16, DiagonalStateSpace.jl) -
export MyDiagonalStateSpaceLayer; # a layer of diagonal state space models, one per channel (Types.jl); build(...) is in Factory.jl
export MyDeepStateSpaceModel; # diagonal state space layers stacked with a GELU between them (Types.jl); build(...) is in Factory.jl
export legs_normal_modes; # the starting eigenvalues and input weights: the normal part of the LegS matrix
export state_kernels; # the response of every state to a unit input
export convolution_kernel; # the convolution kernel of each channel
export causal_convolution; # the causal convolution of each channel with its kernel, with a gradient rule
export run_recurrence; # a layer or model applied one step at a time, with no convolution
# Classification (week 9, Binary.jl) -
export learn; # train a classifier on labeled data
export classify; # predict the labels of new data
export confusion; # the 2 × 2 confusion matrix of actual and predicted labels
# Markov word generator (week 11, L11b, Compute.jl) -
export vocabulary_transition_matrix; # letter-to-letter transition probabilities from a word list
export sample_words; # generate words from those transition probabilities

# L2c lecture material -
# Text representation (week 2, L2c) -
export codepoint_hex;

# L4a lecture material -
# Graph representations (week 4, L4a) -
export adjacency_list, adjacency_matrix, directed_density, read_weighted_edges, representation_report, vertex_ids;

# L4c lecture material -
# Shortest paths on a plain edge list (week 4, L4c) -
export WeightedEdge, bellman_ford, dijkstra, path_cost, reconstruct_path, weighted_edges;

# L5a lecture material -
# Maximum flow: build a flow network and check a flow (week 5, L5a) -
export build_flow_graph, parse_constrained_edge, validate_flow;

# L5c lecture material -
# Linear programming (week 5, L5c) -
export solve_fruit_problem;

# L6a lecture and L6b lab material -
# Flux balance analysis (week 6) -
export solve_flux_balance, check_flux_balance;

# week-03 stack, queue and recursion material -
# Stacks, queues, and balanced delimiters (week 3, L3b) -
export MyStack, MyQueue, isbalanced;

# Fibonacci numbers: iteration, recursion, and memoization (weeks 2 and 3) -
export fibonacci, fibonacci!, memoization_fibonacci!;
export iterative_fibonacci_report, recursive_fibonacci_report; # operation counts, used by the week 3 validation tests

# MDP and RL methods -
# Markov decision processes (weeks 11 and 12, MDP.jl) -
export lookahead; # the value of one action in one state, given the state values U
export backup; # the best lookahead value in one state
export Q; # the table of action values Q(s,a) from the state values U
export policy; # the greedy action in each state, from a Q table
export myrandpolicy; # a random action that keeps the agent on the grid (week 11, L11c)
export myrandstep; # one step: the next state and the reward (week 11, L11c)
export iterative_policy_evaluation; # the state values of a fixed policy
export greedy; # the greedy action and its value in one state

# bandit methods -
# Multi-armed bandits (week 10, Bandit.jl) -
export regret; # the regret of a bandit game, round by round

# Hopfield methods -
# Hopfield networks (Hopfield.jl) -
export recover; # recover a stored memory from a starting state

# Boltzmann machine methods (Boltzmann.jl) -
export sample; # draw states of a Boltzmann machine; the same function as StatsBase.sample

# The Hockin–Mann coagulation model, a submodule: call HockinMannModel.simulate(...) and the others with the module name -
export HockinMannModel;

# The fed-batch bioreactor simulator, a submodule: call FedBatchBioreactor.simulate(...) and the others with the module name -
export FedBatchBioreactor;

# The Chylla-Haase polymerization reactor simulator, a submodule: call ChyllaHaaseReactor.simulate(...) and the others with the module name -
export ChyllaHaaseReactor;

# WMA and MWA methods -
# Online learning (week 10, Online.jl) -
export play; # play the weighted majority algorithm (L10b) or a zero-sum game

# utility/choice methods -
# Utility functions (Indifference.jl) -
export evaluate; # the utility of a basket of goods
export indifference; # points of equal utility (an indifference curve)

# Lab check-ins (CheckIn.jl) -
export checkin_case; # picks one case of a lab's data from the session code

# social-graph market methods -
# A market of traders on a social graph (week 16, L16a, SocialMarket.jl) -
export MyTraderPolicyModel; # a trader's policy: a base rule for each middle color, and the ladder table
export neighborhoodbin; # the bin (-4 to 4) of a trader
export AbstractSocialGraphKind, GridSocialGraph, RandomSocialGraph, PreferentialSocialGraph, SmallWorldSocialGraph; # the kinds of social graph
export MySocialGraphModel; # whom each trader follows, and the chance it looks
export searchgraph; # the social graph as a course directed graph, for findshortestpath(...)
export followercounts; # the number of followers of each trader
export traderpositions, traderlinks; # where each trader sits in a picture of the graph, and the links to draw
export MyOrderModel; # one order in a queue: the trader, the side (1 Buy, -1 Sell), and the step it was placed
export MyDealerModel, dealerprice; # the constant-product dealer and its price
export MySocialMarketModel; # the market: graph, policies, dealer, trader colors, and the two queues
export step!; # one step of the market
export simulate; # a run of the market, with a record of each step
export assignpolicy!; # give a group of traders another policy (policy mixtures)
export learnattention!; # learn whom to follow with the weighted majority algorithm

end # module VLDataScienceMachineLearningPackage
