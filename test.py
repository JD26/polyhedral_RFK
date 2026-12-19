import sys
import eigen as eg
import polyhd as ph

import matplotlib.pyplot as plt
import numpy as np

def test01():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t01/"
	N, eta, nbr_iter = 52, 100, 1000
	print("parameter values :", N, eta, nbr_iter)
	pl = eg.Eigen("Dir", ph.tetrahedron05, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")

def test02():
	print("\tNeumann eigenvalue problem")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t02/"
	N, eta = 32, 60
	nbr_iter = 10
	pl = eg.Eigen("Neu", ph.tetrahedron05, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	eg.Plot3D(ph.tetrahedron05, test_path, "Neu")
	print("--- End ---")

def test03():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 6 facets")
	print("\tTetrahedron with two vertices truncated")
	test_path = "../results/t03/"
	N, eta, nbr_iter = 48, 100, 1000
	print("parameter values :", N, eta, nbr_iter)
	pl = eg.Eigen("Dir", ph.tetrahedron06, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")

def test04():
	pass

def test05():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 7 facets")
	print("\tTetrahedron with three vertices truncated")
	test_path = "../results/t05/"
	N, eta, nbr_iter = 48, 100, 3000
	print("parameter values :", N, eta, nbr_iter)
	pl = eg.Eigen("Dir", ph.tetrahedron07, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 7 facets")
	print("\tTetrahedron with three vertices truncated")

def test06():
	pass

def test07():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 8 facets")
	print("\tTetrahedron with all its vertices truncated")
	test_path = "../results/t07/"
	N, eta, nbr_iter = 48, 100, 3000
	print(f"\tparameter values: N = {N}, eta = {eta}, nbr_iter = {nbr_iter}")
	pl = eg.Eigen("Dir", ph.tetrahedron08, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 8 facets")
	print("\tTetrahedron with all its vertices truncated")

def test08():
	print("\tNeumann eigenvalue problem")
	print("\tPolyhedron with 8 facets")
	print("\tTetrahedron with all its vertices truncated")
	test_path = "../results/t08/"
	N, eta = 24, 60
	nbr_iter = 10
	pl = eg.Eigen("Neu", ph.tetrahedron08, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")

def test09():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 7 facets")
	print("\tCube with one vertex truncated")
	test_path = "../results/t09/"

def test10():
	pass

def test11():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 8 facets")
	print("\tCube with two vertices truncated")
	test_path = "../results/t11/"

def test12():
	pass

def test13():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 9 facets")
	print("\tCube with three vertices truncated")
	test_path = "../results/t13/"
	N, eta, nbr_iter = 48, 100, 5000
	print(f"\tparameter values: N = {N}, eta = {eta}, nbr_iter = {nbr_iter}")
	pl = eg.Eigen("Dir", ph.cube09B, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 9 facets")
	print("\tCube with three vertices truncated")

def test14():
	pass

def test15():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 10 facets")
	print("\tCube with four vertices truncated")
	test_path = "../results/t15/"
	N, eta, nbr_iter = 48, 100, 5000
	print(f"\tparameter values: N = {N}, eta = {eta}, nbr_iter = {nbr_iter}")
	pl = eg.Eigen("Dir", ph.cube10D, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 10 facets")
	print("\tCube with four vertices truncated")

def test16():
	pass

def test17():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 11 facets")
	print("\tCube with five vertices truncated")
	test_path = "../results/t17/"
	N, eta, nbr_iter = 48, 100, 7000
	print(f"\tparameter values: N = {N}, eta = {eta}, nbr_iter = {nbr_iter}")
	pl = eg.Eigen("Dir", ph.cube11C, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 11 facets")
	print("\tCube with five vertices truncated")

def test18():
	pass

def test19():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 12 facets")
	print("\tCube with six vertices truncated")
	test_path = "../results/t19/"
	N, eta, nbr_iter = 48, 100, 7000
	print(f"\tparameter values: N = {N}, eta = {eta}, nbr_iter = {nbr_iter}")
	pl = eg.Eigen("Dir", ph.cube12B, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 12 facets")
	print("\tCube with six vertices truncated")

def test20():
	pass

def test21():
	print("\tRobin eigenvalue problem (alpha = 1.)")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t21/"
	N, eta, nbr_iter = 24, 100, 400
	pl = eg.Eigen("Rob", ph.tetrahedron05, N, eta, test_path)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")

def test22():
	print("\tDirichlet eigenvalue problem (multiplier formulation)")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t22/"
	N, multiplier = 24, 3.19
	nbr_iter = 10
	pl = eg.EigenMultiplier("Dir", ph.tetrahedron05, N, multiplier, test_path)
	eg.Run3DMultiplier(pl, nbr_iter)
	print("--- End ---")

def test23():
	print("\tRobin eigenvalue problem (alpha = 0.01)")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t23/"
	N, eta, nbr_iter = 24, 100, 400
	pl = eg.Eigen("Rob", ph.tetrahedron05, N, eta, test_path, rcoef = 0.01)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")

def test24():
	print("\tRobin eigenvalue problem (alpha = 10.0)")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t24/"
	N, eta, nbr_iter = 24, 100, 400
	pl = eg.Eigen("Rob", ph.tetrahedron05, N, eta, test_path, rcoef = 10.0)
	eg.Run3D(pl, nbr_iter)
	print("--- End ---")

def test25():
	print("\t---Variable step size---")
	test_path = "../results/t33/"
	phl = ph.cube13
	N, eta = 12, 25
	# print(f"> Name: {(phl["name"])}")
	pl = eg.Eigen("Dir", phl, N, eta, test_path)
	eg.Run3DV1(pl)
	#print(f"> Name: {phl["name"]}")
	print("--- End ---")

def test26():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.tetrahedron05
	test_path = "../results/t01/"
	data = [[[1, [1, 2]], [0, [1, 2]]], \
		 	[[4, [2, 0]], [1, [3, 0]]], \
			[[2, [0, 3]], [1, [0, 1]]], \
			[[3, [2, 3]], [1, [2, 3]]]]
	xlim = [-3.9, 3.9] 
	ylim = [-1.4, 4.4]
	lw = 3
	k0 = 0
	fs = (7, 8)
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, -0.49*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig1c.pdf", dpi = 300)

def test27():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.tetrahedron06
	test_path = "../results/t03/"
	data = [[[0, [0, 1]], [1, [0, 1]]], \
		 	[[2, [0, 3]], [1, [1, 2]]], \
			[[4, [1, 0]], [1, [2, 3]]], \
			[[3, [3, 0]], [1, [3, 0]]], \
			[[5, [0, 1]], [0, [2, 3]]]]
	xlim = [-2.5, 3.7] 
	ylim = [-2.2, 2.3]
	lw = 3
	k0 = 1
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, 0.005*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig2c.pdf", dpi = 300)

def test28():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.tetrahedron07
	test_path = "../results/t05/"
	data = [[[1, [2, 3]], [0, [3, 2]]], \
			[[2, [2, 3]], [0, [0, 1]]], \
			[[3, [2, 3]], [0, [3, 4]]], \
			[[4, [2, 3]], [3, [0, 1]]], \
			[[5, [1, 2]], [0, [0, 4]]], \
			[[6, [1, 2]], [0, [1, 2]]]]
	xlim = [-2.58, 4.0] 
	ylim = [-2.6, 2.4]
	lw = 3
	k0 = 0
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, -0.48*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig3c.pdf", dpi = 300)

def test29():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.cube08A
	test_path = "../results/t07/"
	data = [[[4, [0, 1]], [3, [3, 2]]], \
		[[1, [0, 1]], [3, [0, 1]]], \
		[[0, [1, 2]], [4, [3, 2]]], \
		[[5, [2, 3]], [0, [1, 0]]], \
		[[2, [0, 4]], [1, [1, 2]]], \
		[[6, [0, 3]], [2, [4, 3]]], \
		[[7, [1, 2]], [5, [4, 3]]]]
	xlim = [-3.7, 2.8] 
	ylim = [-2.8, 2.8]
	lw = 3
	k0 = 3
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, -0.46*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig4c.pdf", dpi = 300)

def test30():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.cube09B
	test_path = "../results/t13/"
	data = [[[0, [3, 4]], [8, [0, 1]]], \
		[[5, [1, 2]], [8, [1, 2]]], \
		[[3, [0, 4]], [8, [3, 2]]], \
		[[4, [1, 2]], [8, [0, 3]]], \
		[[1, [3, 4]], [3, [2, 3]]], \
		[[6, [0, 1]], [0, [1, 2]]], \
		[[7, [0, 3]], [5, [0, 4]]], \
		[[2, [0, 3]], [4, [4, 3]]]]
	xlim = [-3.0, 3.0] 
	ylim = [-3.5, 3.]
	lw = 3
	k0 = 8
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, -0.06*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig5c.pdf", dpi = 300)

def test31():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.cube10D
	test_path = "../results/t15/"
	data = [
		[[0, [1, 2]], [2, [0, 1]]],
		[[9, [0, 4]], [2, [1, 2]]],
		[[3, [2, 1]], [2, [2, 3]]],
		[[6, [2, 1]], [2, [3, 0]]],
		[[4, [0, 1]], [0, [3, 4]]],
		[[5, [0, 1]], [4, [3, 2]]],
		[[7, [2, 3]], [5, [1, 2]]],
		[[1, [2, 3]], [5, [2, 3]]],
		[[8, [3, 2]], [5, [3, 0]]]
	]
	xlim = [-4.6, 1.9] 
	ylim = [-1.8, 2.8]
	lw = 3
	k0 = 2
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, 1.12*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig6c.pdf", dpi = 300)

def test32():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.cube11C
	test_path = "../results/t17/"
	data = [
		[[6, [1, 2]], [2, [0, 5]]], \
		[[9, [0, 1]], [2, [3, 2]]], \
		[[0, [0, 1]], [6, [0, 1]]], \
		[[1, [0, 1]], [6, [2, 3]]], \
		[[7, [0, 4]], [6, [0, 3]]], \
		[[4, [3, 4]], [9, [2, 1]]], \
		[[8, [0, 4]], [9, [2, 3]]], \
		[[3, [1, 2]], [9, [0, 3]]], \
		[[5, [1, 2]], [7, [2, 3]]], \
		[[10, [3, 4]], [8, [2, 1]]]
	]
	ylim = [-2, 2] 
	xlim = [-3.5, 3.15]
	lw = 3
	k0 = 2
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, (1.225+0.5)*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig7c.pdf", dpi = 300)

def test33():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.cube12B
	test_path = "../results/t19/"
	data = [
		[[4, [2, 3]], [0, [0, 1]]], \
		[[2, [0, 4]], [0, [1, 2]]], \
		[[6, [1, 0]], [0, [2, 3]]], \
		[[7, [2, 1]], [0, [3, 4]]], \
		[[10, [2, 1]], [0, [4, 0]]], \
		[[5, [4, 0]], [10, [3, 4]]], \
		[[3, [1, 2]], [5, [1, 2]]], \
		[[8, [4, 3]], [3, [0, 1]]], \
		[[1, [0, 1]], [3, [2, 3]]], \
		[[11, [3, 4]], [3, [3, 4]]], \
		[[9, [3, 4]], [3, [4, 0]]], \
	]
	ylim = [-1.9, 1.8] 
	xlim = [-1.7, 4.7]
	lw = 3
	k0 = 0
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, (0.145)*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig8c.pdf", dpi = 300)

def test34():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.cube13
	test_path = "../results/t33/"
	data = [
		[[11, [3, 2]], [1, [0, 1]]], \
		[[12, [4, 3]], [1, [1, 2]]], \
		[[7, [0, 5]], [1, [2, 3]]], \
		[[6, [2, 1]], [1, [3, 0]]], \
		[[9, [2, 1]], [11, [5, 0]]], \
		[[10, [0, 4]], [7, [2, 3]]], \
		[[3, [2, 3]], [12, [0, 1]]], \
		[[5, [0, 4]], [12, [1, 2]]], \
		[[0, [3, 2]], [6, [3, 4]]], \
		[[2, [3, 2]], [6, [4, 0]]], \
		[[4, [3, 4]], [0, [0, 1]]], \
		[[8, [1, 2]], [5, [1, 2]]], \
	]
	ylim = [-2.8, 2.8] 
	xlim = [-3.2, 3.05]
	lw = 3
	k0 = 1
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, (0.275)*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig9c.pdf", dpi = 300)

def test35():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.cube14
	test_path = "../results/t34/"
	data = [
		[[7, [0, 1]], [0, [0, 1]]], \
		[[6, [0, 1]], [0, [1, 2]]], \
		[[13, [0, 1]], [0, [2, 3]]], \
		[[10, [1, 0]], [0, [3, 0]]], \
		[[1, [0, 1]], [7, [2, 3]]], \
		[[2, [2, 1]], [13, [4, 5]]], \
		[[8, [1, 0]], [10, [3, 4]]], \
		[[3, [3, 0]], [8, [3, 4]]], \
		[[12, [4, 3]], [3, [0, 1]]], \
		[[11, [4, 3]], [3, [1, 2]]], \
		[[9, [4, 3]], [3, [2, 3]]], \
		[[5, [2, 1]], [12, [5, 0]]], \
		[[4, [0, 3]], [9, [1, 2]]], \
	]
	ylim = [-4.6, 1.6] 
	xlim = [-3.1, 3.1]
	lw = 3
	k0 = 0
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, (0.755+1.0)*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig10c.pdf", dpi = 300)

def test36():
	print("\t---Variable step size---")
	test_path = "../results/t36/"
	phl = ph.tetrahedron04
	N, eta = 12, 100
	print(f"> Name: {phl['name']}")
	pl = eg.Eigen("Dir", phl, N, eta, test_path)
	eg.Run3DV1(pl)
	print(f"> Name: {phl['name']}")
	print("--- End ---")

def test37():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.tetrahedron04
	test_path = "../results/t36/"
	data = [
		[[1, [1, 2]], [0, [0, 1]]],
		[[2, [1, 2]], [0, [1, 2]]],
		[[3, [2, 1]], [0, [2, 0]]]
	]
	ylim = [-2.0, 3.33] 
	xlim = [-3.8, 3.9]
	lw = 3
	k0 = 0
	eg.CreateNetV2(test_path, phl, k0, data, lw, xlim, ylim, (1.237)*np.pi, axes)
	fig.tight_layout()
	plt.show()
	fig.savefig("../tex/Fig0c.pdf", dpi = 300)

def test38():
	fig, axes = plt.subplots(figsize=(8, 8))
	phl = ph.cube14
	path = "../results/t34/"
	data = [
		[[7, [0, 1]], [0, [0, 1]]], \
		[[6, [0, 1]], [0, [1, 2]]], \
		[[13, [0, 1]], [0, [2, 3]]], \
		[[10, [1, 0]], [0, [3, 0]]], \
		[[1, [0, 1]], [7, [2, 3]]], \
		[[2, [2, 1]], [13, [4, 5]]], \
		[[8, [1, 0]], [10, [3, 4]]], \
		[[3, [3, 0]], [8, [3, 4]]], \
		[[12, [4, 3]], [3, [0, 1]]], \
		[[11, [4, 3]], [3, [1, 2]]], \
		[[9, [4, 3]], [3, [2, 3]]], \
		[[5, [2, 1]], [12, [5, 0]]], \
		[[4, [0, 3]], [9, [1, 2]]], \
	]
	ylim = [-4.6, 1.6] 
	xlim = [-3.1, 3.1]
	lw = 3
	k0 = 0
	
	coor = np.load(path + "Dir3D_" + phl["name"] + "_coor.npy")
	A, b = coor[-1][:,:-1], coor[-1][:,-1]
	K = phl["K"]
	
	domain, facet_tags, marks, num_tetrahedrons, \
	facet_vertices_idx, just_vertices = \
	eg.create_domain_3d_index_vert(K, A, b, 0.25)
	
	print("index : vertex")
	for jv in just_vertices:
		print(jv[0],":",jv[1])
	
	print("faces:")
	for fv in facet_vertices_idx:
		print(fv)

	L = facet_vertices_idx[6]
	x0 = just_vertices[L[0]][1]
	x1 = just_vertices[L[1]][1]
	x2 = just_vertices[L[2]][1]
	x3 = just_vertices[L[3]][1]
	x4 = just_vertices[L[4]][1]
	x5 = just_vertices[L[5]][1]

	n0 = np.linalg.norm(x0-x1)
	n1 = np.linalg.norm(x1-x2)
	n2 = np.linalg.norm(x2-x3)
	n3 = np.linalg.norm(x3-x4)
	n4 = np.linalg.norm(x4-x5)
	n5 = np.linalg.norm(x5-x0)
	print(n0, n1, n2, n3, n4, n5)
	
	# print(n0/n1)
	# print(n2/n1)

	# print(n4/n3)
	# print(n4/n5)
	
	print((n1+n3+n5)/(n0+n2+n4))

	2.4916154187097628
	2.4804898995147378
	2.4488827529107913
	2.448162392840246
	2.4866824804531356

def test42():
	print("\t---Variable step size---")
	test_path = "../results/t42/"
	phl = ph.tetrahedron05
	N, eta = 15.5, 60
	# print(f"> Name: {(phl["name"])}")
	pl = eg.Eigen("Dir", phl, N, eta, test_path)
	eg.Run3DV1(pl)
	#print(f"> Name: {phl["name"]}")
	print("--- End ---")

test_functions = {
	"01": test01,
	"02": test02,
	"03": test03,
	"04": test04,
	"05": test05,
	"06": test06,
	"07": test07,
	"08": test08,
	"09": test09,
	"10": test10,
	"11": test11,
	"12": test12,
	"13": test13,
	"14": test14,
	"15": test15,
	"16": test16,
	"17": test17,
	"18": test18,
	"19": test19,
	"20": test20,
	"21": test21,
	"22": test22,
	"23": test23,
	"24": test24,
	"25": test25,
	"26": test26,
	"27": test27,
	"28": test28,
	"29": test29,
	"30": test30,
	"31": test31,
	"32": test32,
	"33": test33,
	"34": test34,
	"35": test35,
	"36": test36,
	"37": test37,
	"38": test38,
	"42": test42,
}

def main():
	if len(sys.argv) != 2:
		print("Usage: python tests.py <test_id>")
		print("Example: python tests.py 01")
		return

	test_id = sys.argv[1]

	if test_id in test_functions:
		test_functions[test_id]()
	else:
		print(f"Error: test_id '{test_id}' not recognized.")

if __name__ == "__main__":
	main()