import sys
import numpy as np
import eigen as eg
import polyhd as ph

def test01():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t01/"
	eg.Plot3D(ph.tetrahedron05, test_path, "Dir")
	eg.PlotPL(ph.tetrahedron05, test_path, "Dir", 3)
	print(np.load(test_path + "Dir3D_tetrahedron05_eigv.npy"))

def test02():
	print("\tNeumann eigenvalue problem")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t02/"
	eg.Plot3D(ph.tetrahedron05, test_path, "Neu")
	eg.PlotPL(ph.tetrahedron05, test_path, "Neu", 3)

def test03():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 6 facets")
	print("\tTetrahedron with two vertices truncated")
	test_path = "../results/t03/"
	eg.Plot3D(ph.tetrahedron06, test_path, "Dir")
	eg.PlotPL(ph.tetrahedron06, test_path, "Dir", 3)
	print(np.load(test_path + "Dir3D_tetrahedron06_eigv.npy"))

def test04():
	pass

def test05():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 7 facets")
	print("\tTetrahedron with three vertex truncated")
	test_path = "../results/t05/"
	eg.Plot3D(ph.tetrahedron07, test_path, "Dir")
	eg.PlotPL(ph.tetrahedron07, test_path, "Dir", 3)

def test06():
	pass

def test07():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 8 facets")
	print("\tTetrahedron with all its vertices truncated")
	test_path = "../results/t07/"
	eg.Plot3D(ph.tetrahedron08, test_path, "Dir")
	eg.PlotPL(ph.tetrahedron08, test_path, "Dir", 3)

def test08():
	print("\tNeumann eigenvalue problem")
	print("\tPolyhedron with 8 facets")
	print("\tTetrahedron with all its vertices truncated")
	test_path = "../results/t08/"
	eg.Plot3D(ph.tetrahedron08, test_path, "Neu")
	eg.PlotPL(ph.tetrahedron08, test_path, "Neu", 3)

def test09():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 7 facets")
	print("\Cube with one vertex truncated")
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
	eg.Plot3D(ph.cube09B, test_path, "Dir")
	eg.PlotPL(ph.cube09B, test_path, "Dir", 3)
	print(np.load(test_path + "Dir3D_cube09B_eigv.npy"))

def test14():
	pass

def test15():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 10 facets")
	print("\tCube with four vertices truncated")
	test_path = "../results/t15/"
	eg.Plot3D(ph.cube10D, test_path, "Dir")
	eg.PlotPL(ph.cube10D, test_path, "Dir", 3)

def test16():
	pass

def test17():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 11 facets")
	print("\Cube with five vertices truncated")
	test_path = "../results/t17/"
	eg.Plot3D(ph.cube11C, test_path, "Dir")
	eg.PlotPL(ph.cube11C, test_path, "Dir", 3)

def test18():
	pass

def test19():
	print("\tDirichlet eigenvalue problem")
	print("\tPolyhedron with 12 facets")
	print("\Cube with six vertices truncated")
	test_path = "../results/t19/"
	eg.Plot3D(ph.cube12B, test_path, "Dir")
	eg.PlotPL(ph.cube12B, test_path, "Dir", 3)


def test20():
	pass

def test21():
	print("\tRobin eigenvalue problem")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t21/"
	eg.Plot3D(ph.tetrahedron05, test_path, "Rob")
	eg.PlotPL(ph.tetrahedron05, test_path, "Rob", 3)

def test22():
	print("\tDirichlet eigenvalue problem (multiplier formulation)")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t22/"
	eg.Plot3D(ph.tetrahedron05, test_path, "Dir")
	#eg.PlotPL(ph.tetrahedron05, test_path, "Dir", 3)

def test23():
	print("\tRobin eigenvalue problem (alpha = 0.01)")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t23/"
	eg.Plot3D(ph.tetrahedron05, test_path, "Rob")
	eg.PlotPL(ph.tetrahedron05, test_path, "Rob", 3)

def test24():
	print("\tRobin eigenvalue problem (alpha = 10.0)")
	print("\tPolyhedron with 5 facets")
	print("\tTetrahedron with one vertex truncated")
	test_path = "../results/t24/"
	eg.Plot3D(ph.tetrahedron05, test_path, "Rob")
	eg.PlotPL(ph.tetrahedron05, test_path, "Rob", 3)

def test25():
	print("\t---Variable step size---")
	test_path = "../results/t34/"
	eg.Plot3D(ph.cube14, test_path, "Dir")
	eg.PlotPL(ph.cube14, test_path, "Dir", 3)
	#print(np.load(test_path + "Dir3D_tetrahedron05_eigv.npy"))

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
}

def main():
	if len(sys.argv) != 2:
		print("Usage: python load.py <test_id>")
		print("Example: python load.py 01")
		return

	test_id = sys.argv[1]

	if test_id in test_functions:
		test_functions[test_id]()
	else:
		print(f"Error: test_id '{test_id}' not recognized.")

if __name__ == "__main__":
	main()
